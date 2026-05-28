"""Industrial Park Visitor Registration Voice Agent.

A voice AI agent that receives phone calls, collects visitor information
through natural conversation, and pushes notifications to security staff via WeChat.
"""

import logging
import textwrap
from dataclasses import dataclass, field
from datetime import datetime
from typing import Annotated, Optional

from dotenv import load_dotenv
from pydantic import Field

from livekit.agents import Agent, AgentServer, AgentSession, JobContext, RunContext, cli, inference
from livekit.agents.llm import function_tool
from livekit.plugins import silero

from notifier import VisitorInfo, create_notifier
from visitor_store import VisitorRecord, VisitorStore

logger = logging.getLogger("visitor-agent")
logger.setLevel(logging.INFO)

load_dotenv(".env.local")

store = VisitorStore()
_notifier = create_notifier()


@dataclass
class UserData:
    plate_number: str | None = None
    target_company: str | None = None
    visitor_phone: str | None = None
    visit_purpose: str | None = None
    visitor_name: str | None = None
    entry_time: str | None = None
    confirmed: bool = False
    last_visit: dict | None = None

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


def _format_time(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M")


# --- Function Tools ---

_collected_fields: set[str] = set()


@function_tool()
async def update_plate(
    plate: Annotated[str, Field(description="Vehicle license plate number, e.g. 沪A12345")],
    context: RunContext_T,
) -> str:
    userdata = context.userdata
    userdata.plate_number = plate
    _collected_fields.add("plate")
    return f"车牌 {plate} 已记录"


@function_tool()
async def update_company(
    company: Annotated[str, Field(description="Name of the company in the park the visitor is visiting")],
    context: RunContext_T,
) -> str:
    userdata = context.userdata
    userdata.target_company = company
    _collected_fields.add("company")
    return f"找 {company}，收到"


@function_tool()
async def update_phone(
    phone: Annotated[str, Field(description="Visitor's mobile phone number")],
    context: RunContext_T,
) -> str:
    userdata = context.userdata
    userdata.visitor_phone = phone
    _collected_fields.add("phone")
    return f"手机号 {phone} 已记录"


@function_tool()
async def update_purpose(
    purpose: Annotated[str, Field(description="Purpose of the visit, e.g. 送货, 拜访, 面试")],
    context: RunContext_T,
) -> str:
    userdata = context.userdata
    userdata.visit_purpose = purpose
    _collected_fields.add("purpose")
    return f"好的，{purpose}"


@function_tool()
async def update_name(
    name: Annotated[str, Field(description="Visitor's name or how they prefer to be addressed")],
    context: RunContext_T,
) -> str:
    userdata = context.userdata
    userdata.visitor_name = name
    return f"好的，{name}"


@function_tool()
async def confirm_registration(context: RunContext_T) -> str:
    userdata = context.userdata

    if not userdata.plate_number:
        return "请先告诉我车牌号"
    if not userdata.target_company:
        return "请先告诉我要找哪家公司"
    if not userdata.visitor_phone:
        return "请先告诉我手机号"
    if not userdata.visit_purpose:
        return "请先告诉我来访事由"

    userdata.entry_time = _format_time(datetime.now())
    userdata.confirmed = True

    record = VisitorRecord(
        plate_number=userdata.plate_number,
        target_company=userdata.target_company,
        visitor_phone=userdata.visitor_phone,
        visit_purpose=userdata.visit_purpose,
        entry_time=userdata.entry_time,
        visitor_name=userdata.visitor_name,
    )
    store.add(record)

    if _notifier:
        _notifier.notify(userdata.to_visitor_info())

    return (
        f"好的！{userdata.plate_number}，{userdata.target_company}，"
        f"已通知门卫，请稍等放行，再见！"
    )


def _build_instructions(phone: str | None = None, plate: str | None = None, last_visit: dict | None = None) -> str:
    if last_visit:
        purpose = last_visit.get("visit_purpose", "送货")
        company = last_visit.get("target_company", "")
        time = last_visit.get("entry_time", "")[:10]
        return textwrap.dedent(
            f"""\
            You are a friendly security guard at an industrial park entrance.
            You MUST respond in Chinese.

            IMPORTANT: A known visitor is calling from {phone or 'unknown'}.
            Their previous visit was on {time} to {company} for {purpose}.
            Greet them warmly by name (if known) and ask if they're here for the same reason.
            Example: "张师傅您好，今天是不是和上周一样来{company}{purpose}？"
            If they confirm, update the record and push notification.
            Keep it brief - 1 to 2 sentences max.
            """
        ).strip()

    return textwrap.dedent(
        """\
        You are a friendly security guard at an industrial park entrance.
        You MUST respond in Chinese.

        Your job is to collect visitor information naturally and efficiently.
        Collect these 5 fields: 车牌号、找哪家公司、手机号、来访事由、入场时间（自动记录）

        RULES - CRITICAL:
        1. Keep responses SHORT: 1-3 sentences maximum. NEVER be verbose.
        2. Ask ONE question at a time unless combining is natural.
        3. When the user provides information unprompted, extract ALL fields you can from their response.
           For example, if user says "沪A12345，来蓝色鲸鱼送货的" — extract both plate AND purpose.
        4. After collecting all 4 key fields (plate, company, phone, purpose), call confirm_registration immediately.
        5. NEVER read back all fields one by one. Just confirm briefly and end the call.
        6. If user provides name, use it in the confirmation.
        7. Do NOT ask for the entry time — it is recorded automatically.
        8. Be warm but efficient. This is a fast-paced gate, not a leisurely conversation.

        CONVERSATION EXAMPLES (mimic these):
        - "您好，请说下车牌号、找哪家公司、什么事儿？" (combine all into one question)
        - "收到，手机号方便留一下吗？"
        - "好的！已通知门卫，请稍等放行，再见！"

        Tool usage:
        - update_plate, update_company, update_phone, update_purpose, update_name: use when user provides that info
        - confirm_registration: call when ALL fields (plate, company, phone, purpose) are collected
        """
    ).strip()


class VisitorAgent(Agent):
    def __init__(self, phone: str | None = None, plate: str | None = None, last_visit: dict | None = None) -> None:
        super().__init__(
            instructions=_build_instructions(phone=phone, plate=plate, last_visit=last_visit),
            llm=inference.LLM(
                model="openai/gpt-4.1-mini",
                extra_kwargs={"parallel_tool_calls": False},
            ),
            tts=inference.TTS(model="cartesia/sonic-3"),
        )
        self._phone = phone
        self._plate = plate
        self._last_visit = last_visit


server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: JobContext):
    ctx.log_context_fields["room"] = ctx.room.name

    userdata = UserData()

    recent = store.find_recent(plate_number=None, visitor_phone=None, days=7)
    last_visit = None
    greeting = "您好，请说下车牌号、找哪家公司、什么事儿？"

    agent = VisitorAgent(
        phone=None,
        plate=None,
        last_visit=None,
    )

    session = AgentSession[UserData](
        userdata=userdata,
        stt=inference.STT(model="deepgram/nova-3"),
        llm=inference.LLM(model="openai/gpt-4.1-mini"),
        tts=inference.TTS(model="cartesia/sonic-3"),
        vad=silero.VAD.load(),
        max_tool_steps=10,
    )

    await session.start(agent=agent, room=ctx.room)
    await ctx.connect()

    await session.generate_reply(
        text=greeting,
        tool_choice="none",
    )


if __name__ == "__main__":
    cli.run_app(server)
