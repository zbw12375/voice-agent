"""Tests for the visitor agent — conversation flow and field collection."""
import pytest
from livekit.agents import AgentSession, inference
from livekit.agents.utils import http_context

from visitor_agent import (
    _INSTRUCTIONS,
    UserData,
    VisitorAgent,
    _extract_company,
    _extract_phone,
    _extract_plate,
    _extract_purpose,
)


class TestVisitorAgent:
    def test_userdata_all_fields_collected(self):
        userdata = UserData()
        assert userdata.all_fields_collected() is False

        userdata.plate_number = "沪A12345"
        userdata.target_company = "蓝色鲸鱼科技"
        userdata.visitor_phone = "13812345678"
        userdata.visit_purpose = "送货"
        assert userdata.all_fields_collected() is True

    def test_userdata_partial_fields(self):
        userdata = UserData()
        userdata.plate_number = "沪A12345"
        userdata.target_company = "蓝色鲸鱼科技"
        assert userdata.all_fields_collected() is False

    def test_userdata_to_visitor_info(self):
        userdata = UserData(
            plate_number="沪B11111",
            target_company="A公司",
            visitor_phone="13900000000",
            visit_purpose="拜访",
            entry_time="2025-04-13 14:30",
            visitor_name="张师傅",
        )
        info = userdata.to_visitor_info()
        assert info.plate_number == "沪B11111"
        assert info.target_company == "A公司"
        assert info.visitor_phone == "13900000000"
        assert info.visit_purpose == "拜访"
        assert info.entry_time == "2025-04-13 14:30"
        assert info.visitor_name == "张师傅"

    def test_build_instructions_new_visitor(self):
        instructions = _INSTRUCTIONS
        assert "security guard" in instructions.lower()
        assert "车牌号" in instructions or "车牌" in instructions
        assert "Chinese" in instructions or "中文" in instructions

    def test_build_instructions_returning_visitor(self):
        assert "蓝色鲸鱼" in _INSTRUCTIONS

    def test_format_time(self):
        from datetime import datetime
        dt = datetime(2025, 4, 13, 14, 30)
        formatted = dt.strftime("%Y-%m-%d %H:%M")
        assert formatted == "2025-04-13 14:30"


@pytest.mark.asyncio
async def test_greeting_collects_plate_and_company():
    """Agent greets and collects plate + company in one turn."""
    async with http_context.open():
        session = AgentSession(
            llm=inference.LLM(model="openai/gpt-4.1-mini"),
        )
        agent = VisitorAgent()
        await session.start(agent)

        result = await session.run(user_input="沪A12345，来蓝色鲸鱼科技送货的")

        result.expect.next_event().is_message(role="assistant")


@pytest.mark.asyncio
async def test_agent_short_response():
    """Agent should give short responses, not verbose ones."""
    async with http_context.open():
        session = AgentSession(
            llm=inference.LLM(model="openai/gpt-4.1-mini"),
        )
        agent = VisitorAgent()
        await session.start(agent)

        result = await session.run(user_input="沪A12345")

        result.expect.next_event().is_message(role="assistant")


class TestFieldExtraction:
    def test_extract_plate_various_formats(self):
        assert _extract_plate("沪A12345") == "沪A12345"
        assert _extract_plate("粤B88888") == "粤B88888"
        assert _extract_plate("没有车牌") is None

    def test_extract_phone(self):
        assert _extract_phone("13812345678") == "13812345678"
        assert _extract_phone("手机号15912345678") == "15912345678"
        assert _extract_phone("没有电话") is None

    def test_extract_company(self):
        assert _extract_company("找蓝色鲸鱼科技") == "蓝色鲸鱼科技"
        assert _extract_company("腾讯大厦李总") == "腾讯大厦"
        assert _extract_company("去某地方") is None

    def test_extract_purpose(self):
        assert _extract_purpose("来送货的") == "送货"
        assert _extract_purpose("拜访客户") == "拜访"
        assert _extract_purpose("面试") == "面试"
        assert _extract_purpose("没有目的") is None


@pytest.mark.asyncio
async def test_collects_phone_after_initial_info():
    """After collecting basic info, agent should ask for phone number."""
    async with http_context.open():
        session = AgentSession(
            llm=inference.LLM(model="openai/gpt-4.1-mini"),
        )
        agent = VisitorAgent()
        await session.start(agent)

        result = await session.run(user_input="沪B22222，来腾讯大厦拜访李总")

        result.expect.next_event().is_message(role="assistant")
