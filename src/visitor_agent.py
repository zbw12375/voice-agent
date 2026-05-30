"""Industrial Park Visitor Registration Voice Agent.

A voice AI agent that receives phone calls, collects visitor information
through natural conversation, and pushes notifications to security staff via WeChat.

Conversation flow:
  1. System: "您好，请问车牌号多少，今天找哪家公司，什么事儿？" (via TTS, no LLM)
  2. Visitor: provides plate, company, purpose
     System sends combined text to LLM for next questions
  3. Continue conversation until all fields collected
"""

import asyncio
import logging
import os
import re
import textwrap
from dataclasses import dataclass
from datetime import datetime

from dotenv import load_dotenv
from livekit import rtc
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    JobProcess,
    RunContext,
    cli,
    inference,
)
from livekit.agents.llm import ChatContext, ChatMessage, function_tool
from livekit.plugins import silero, openai
# 修复：让硅基流动 TTS 使用 AudioChunkedStream 而非 SSEChunkedStream
from livekit.plugins.openai import tts as openai_tts
openai_tts.AUDIO_STREAM_MODELS.update({
    "fnlp/MOSS-TTSD-v0.5",
    "FunAudioLLM/CosyVoice2-0.5B",
    "fishaudio/fish-speech-1.5",
})

from notifier import VisitorInfo, create_notifier
from visitor_store import VisitorRecord, VisitorStore

logger = logging.getLogger("visitor-agent")
logger.setLevel(logging.INFO)

# 文件日志处理器
log_dir = os.path.join(os.path.dirname(__file__), "..", "logs")
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, "agent_conversation.log")
fh = logging.FileHandler(log_file, encoding="utf-8")
fh.setLevel(logging.INFO)
fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S"))
logger.addHandler(fh)

# 同时输出到控制台
ch = logging.StreamHandler()
ch.setLevel(logging.INFO)
ch.setFormatter(logging.Formatter("%(asctime)s.%(msecs)03d %(levelname)s %(name)s %(message)s", datefmt="%H:%M:%S"))
logger.addHandler(ch)

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

store = VisitorStore()
_notifier = create_notifier()

# 第一轮的系统问题（由代码/TTS直接说出）
FIRST_QUESTION = "您好，请问车牌号多少，今天找哪家公司，什么事儿？"


@dataclass
class UserData:
    plate_number: str | None = None
    target_company: str | None = None
    visitor_phone: str | None = None
    visit_purpose: str | None = None
    visitor_name: str | None = None
    entry_time: str | None = None
    # 防止重复触发
    save_triggered: bool = False
    # 是否已发送第一轮问题
    first_question_sent: bool = False
    # 保存对话历史用于发送给模型
    conversation_log: str = ""

    def all_fields_collected(self) -> bool:
        return all(
            [
                self.plate_number,
                self.target_company,
                self.visitor_phone,
                self.visit_purpose,
            ]
        )

    def to_visitor_info(self) -> VisitorInfo:
        return VisitorInfo(
            plate_number=self.plate_number or "",
            target_company=self.target_company or "",
            visitor_phone=self.visitor_phone or "",
            visit_purpose=self.visit_purpose or "",
            entry_time=self.entry_time or "",
            visitor_name=self.visitor_name,
        )


RunContext_T = RunContext[UserData]


# --- Function Tools ---


@function_tool()
async def save_and_notify(context: RunContext_T) -> str:
    """Save visitor record and send WeChat push notification.
    Call this ONLY when all 4 fields (plate, company, phone, purpose) are collected."""
    userdata = context.userdata

    userdata.entry_time = datetime.now().strftime("%Y-%m-%d %H:%M")

    record = VisitorRecord(
        plate_number=userdata.plate_number or "",
        target_company=userdata.target_company or "",
        visitor_phone=userdata.visitor_phone or "",
        visit_purpose=userdata.visit_purpose or "",
        entry_time=userdata.entry_time,
        visitor_name=userdata.visitor_name,
    )
    store.add(record)
    logger.info(f"Record saved: {record.plate_number}")

    if _notifier:
        ok = _notifier.notify(userdata.to_visitor_info())
        logger.info(f"PushPlus notification: {'OK' if ok else 'FAILED'}")

    parts = [userdata.plate_number, userdata.target_company, userdata.visit_purpose]
    info = "，".join(p for p in parts if p)
    return f"好的！{info}，已通知门卫，请稍等放行，再见！"


_INSTRUCTIONS = textwrap.dedent(
    """\
    你是工业园区的门卫。对话要非常简洁，每句不超过10个字。

    重要规则：
    - 每句话必须控制在10个字以内
    - 绝对不要添加任何额外解释或复述
    - 不要出现"好的"、"请问"等多余词汇
    - 保持语气干脆利落
    - 始终用中文
    - 不要说"系统指令"、"工具调用"等词
    - 手机号确认后直接调用save_and_notify
    """
).strip()


class VisitorAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions=_INSTRUCTIONS,
            # LLM: 使用硅基流动 DeepSeek
            llm=openai.LLM(
                model="deepseek-ai/DeepSeek-V3.2",
                base_url="https://api.siliconflow.cn/v1",
                api_key=os.getenv("SILICONFLOW_API_KEY"),
            ),
            # TTS: 使用硅基流动 MOSS-TTSD（中文对话效果好）
            tts=openai.TTS(
                model="fnlp/MOSS-TTSD-v0.5",
                voice="fnlp/MOSS-TTSD-v0.5:alex",
                base_url="https://api.siliconflow.cn/v1",
                api_key=os.getenv("SILICONFLOW_API_KEY"),
                response_format="mp3",
            ),
        )

    async def on_enter(self) -> None:
        """第一轮由代码/TTS直接说出，不通过模型"""
        userdata: UserData = self.session.userdata
        userdata.first_question_sent = True

        # 初始化对话历史
        userdata.conversation_log = FIRST_QUESTION

        # 使用 generate_reply 直接合成语音说出第一句话
        await self.session.generate_reply(
            user_input=FIRST_QUESTION,
        )
        logger.info(f"[SYSTEM TTS] {FIRST_QUESTION}")

    async def on_user_turn_completed(
        self, turn_ctx: ChatContext, new_message: ChatMessage
    ) -> None:
        """处理用户输入：提取信息，并决定下一步"""
        if self.session.userdata is None:
            return
        userdata: UserData = self.session.userdata

        # 获取用户最新输入的文本
        user_text = new_message.text_content if hasattr(new_message, 'text_content') else ""
        logger.info(f"Processing user input: {user_text}")

        if not user_text:
            return

        # 提取用户回答的信息
        if not userdata.plate_number:
            userdata.plate_number = _extract_plate(user_text)
        if not userdata.target_company:
            userdata.target_company = _extract_company(user_text)
        if not userdata.visit_purpose:
            userdata.visit_purpose = _extract_purpose(user_text)
        if not userdata.visitor_phone:
            extracted_phone = _extract_phone(user_text)
            if extracted_phone:
                userdata.visitor_phone = extracted_phone
                logger.info(f"Phone extracted: {extracted_phone}")

        logger.info(f"Extracted - plate: {userdata.plate_number}, company: {userdata.target_company}, phone: {userdata.visitor_phone}, purpose: {userdata.visit_purpose}")

        # 判断下一步
        missing = self._get_missing_fields(userdata)
        
        if not missing:
            # 所有字段都齐了，调用保存
            await self._trigger_save(userdata)
        elif "visitor_phone" in missing and len(missing) == 1:
            # 只缺手机号，强制问手机号
            await self._force_ask_phone()
        else:
            # 缺少其他信息，让模型追问
            await self._model_ask_missing(missing, userdata)

    def _get_missing_fields(self, userdata: UserData) -> list[str]:
        """获取还缺少的字段"""
        missing = []
        if not userdata.plate_number:
            missing.append("plate_number")
        if not userdata.target_company:
            missing.append("target_company")
        if not userdata.visit_purpose:
            missing.append("visit_purpose")
        if not userdata.visitor_phone:
            missing.append("visitor_phone")
        return missing

    async def _force_ask_phone(self) -> None:
        """强制模型只问手机号"""
        await self.session.generate_reply(
            user_input="只说一句话：收到，手机号方便留一下吗？",
        )

    async def _trigger_save(self, userdata: UserData) -> None:
        """触发保存并通知"""
        userdata.entry_time = datetime.now().strftime("%Y-%m-%d %H:%M")
        userdata.save_triggered = True

        record = VisitorRecord(
            plate_number=userdata.plate_number or "",
            target_company=userdata.target_company or "",
            visitor_phone=userdata.visitor_phone or "",
            visit_purpose=userdata.visit_purpose or "",
            entry_time=userdata.entry_time,
            visitor_name=userdata.visitor_name,
        )
        store.add(record)
        logger.info(f"Record saved: {record.plate_number}")

        if _notifier:
            ok = _notifier.notify(userdata.to_visitor_info())
            logger.info(f"PushPlus notification: {'OK' if ok else 'FAILED'}")

        parts = [userdata.plate_number, userdata.target_company, userdata.visit_purpose]
        info = "，".join(p for p in parts if p)
        
        await self.session.generate_reply(
            user_input=f"只说一句话：好的！{info}，已通知门卫，请稍等放行，再见！",
        )

    async def _model_ask_missing(self, missing: list[str], userdata: UserData) -> None:
        """让模型追问缺少的字段"""
        # 构建提示词，只让模型问一个问题
        field_map = {
            "plate_number": "车牌号",
            "target_company": "公司名",
            "visit_purpose": "事由",
            "visitor_phone": "手机号",
        }
        missing_names = [field_map[f] for f in missing]
        question = "、".join(missing_names)
        
        prompt = f"""对话历史：
系统：您好，请问车牌号多少，今天找哪家公司，什么事儿？
用户：{userdata.plate_number or '未提供'}、{userdata.target_company or '未提供'}、{userdata.visit_purpose or '未提供'}

当前缺少：{question}
只问一个最关键的问题，控制在10个字以内。"""
        
        await self.session.generate_reply(user_input=prompt)

    async def on_agent_started_replying(self, model_output: str) -> None:
        """记录 Agent 的回复到日志"""
        logger.info(f"[AGENT REPLY] {model_output}")


def _extract_plate(text: str) -> str | None:
    # 匹配标准格式：省份简称 + 字母 + 数字/字母
    m = re.search(r"[京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼使][A-Za-z][A-Za-z0-9]{4,6}", text)
    if m:
        return m.group(0).upper()

    # 匹配 "沪A12345" 这种已经分开的格式
    m = re.search(r"([京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼使][A-Z])\s*([0-9]{4,6})", text, re.IGNORECASE)
    if m:
        return m.group(1).upper() + m.group(2)

    # 匹配纯字母+数字格式的车牌（如 "A12345"）
    m = re.search(r"(?<![A-Za-z0-9])([A-Z][A-Z0-9]{4,6})(?![A-Za-z0-9])", text)
    if m:
        return m.group(1).upper()

    # 匹配 "5A888" 这种数字开头格式
    m = re.search(r"(?<![A-Za-z0-9])([0-9]{1,2}[A-Z][A-Z0-9]{3,5})(?![A-Za-z0-9])", text)
    if m:
        return m.group(1).upper()

    return None


def _extract_phone(text: str) -> str | None:
    # 首先尝试直接匹配标准手机号格式
    m = re.search(r"1[3-9]\d{9}", text)
    if m:
        return m.group(0)

    # 清理文本中的常见STT错误和干扰
    cleaned = text

    # 处理 STT 常犯的错误映射
    cleaned = cleaned.replace("互", "沪")
    cleaned = cleaned.replace("为", "A")
    cleaned = cleaned.replace("音", "1")
    cleaned = cleaned.replace("耐", "来")
    cleaned = cleaned.replace("晶有", "鲸鱼")

    cleaned = re.sub(r"万", "", cleaned)
    cleaned = re.sub(r"[,，、。.\s]+", "", cleaned)
    cleaned = cleaned.replace("O", "0").replace("o", "0")
    cleaned = re.sub(r"系列[一二三四五六七八九零0-9]*号?", "", cleaned)
    cleaned = re.sub(r"号$", "", cleaned)
    chinese_digits = ["零", "一", "二", "三", "四", "五", "六", "七", "八", "九", "幺"]
    for digit in chinese_digits:
        cleaned = re.sub(rf"(?<!\d){digit}(?!\d)", "", cleaned)

    m = re.search(r"1[3-9]\d{9}", cleaned)
    if m:
        return m.group(0)

    digits_only = re.sub(r"[^\d]", "", cleaned)
    for i in range(len(digits_only) - 10):
        candidate = digits_only[i:i + 11]
        if candidate[0] == "1" and candidate[1] in "3456789":
            return candidate

    return None


def _extract_company(text: str) -> str | None:
    companies = re.findall(
        r"(?:找|到|去|拜访)?([\u4e00-\u9fa5]{2,10}(?:科技|公司|大厦|集团|企业|工厂|中心|园区))",
        text
    )
    if companies:
        return max(companies, key=len)

    m = re.search(r"(?:来|到|去|找|拜访)\s*([\u4e00-\u9fa5]{2,8}?)(?:公司|大厦|集团)?\s*(?:送货|办事|找人)?$", text)
    if m:
        return m.group(1)

    companies = re.findall(
        r"(?:找|到|去|拜访)?([\u4e00-\u9fa5]{2,8}?公司)",
        text
    )
    if companies:
        return max(companies, key=len)

    return None


def _extract_purpose(text: str) -> str | None:
    purposes = re.findall(r"(?:送货|拜访|面试|参观|维修|安装|调试|提货|检修)", text)
    return purposes[0] if purposes else None


server = AgentServer()


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


server.setup_fnc = prewarm


@server.rtc_session()
async def entrypoint(ctx: JobContext):
    ctx.log_context_fields["room"] = ctx.room.name

    userdata = UserData()

    session = AgentSession[UserData](
        userdata=userdata,
        # LLM: 使用硅基流动 DeepSeek
        llm=openai.LLM(
            model="deepseek-ai/DeepSeek-V3.2",
            base_url="https://api.siliconflow.cn/v1",
            api_key=os.getenv("SILICONFLOW_API_KEY"),
        ),
        # STT: 使用硅基流动 SenseVoice（免费中文好）
        stt=openai.STT(
            model="FunAudioLLM/SenseVoiceSmall",
            base_url="https://api.siliconflow.cn/v1",
            api_key=os.getenv("SILICONFLOW_API_KEY"),
            language="zh",
        ),
        # TTS: 使用硅基流动 MOSS-TTSD（中文对话效果好）
        tts=openai.TTS(
            model="fnlp/MOSS-TTSD-v0.5",
            voice="fnlp/MOSS-TTSD-v0.5:alex",
            base_url="https://api.siliconflow.cn/v1",
            api_key=os.getenv("SILICONFLOW_API_KEY"),
            response_format="mp3",
        ),
        vad=ctx.proc.userdata.get("vad") or silero.VAD.load(),
        max_tool_steps=10,
    )

    await ctx.connect()
    await session.start(agent=VisitorAgent(), room=ctx.room)


if __name__ == "__main__":
    cli.run_app(server)
