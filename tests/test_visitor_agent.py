"""Tests for the visitor agent — conversation flow and field collection."""

import textwrap
from unittest.mock import patch, MagicMock

import pytest
from livekit.agents import AgentSession, inference, llm

from visitor_agent import VisitorAgent, UserData, _build_instructions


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
        instructions = _build_instructions()
        assert "security guard" in instructions.lower()
        assert "车牌号" in instructions or "车牌" in instructions
        assert "Chinese" in instructions or "中文" in instructions

    def test_build_instructions_returning_visitor(self):
        last = {
            "visit_purpose": "送货",
            "target_company": "蓝色鲸鱼",
            "entry_time": "2025-04-06 10:00",
        }
        instructions = _build_instructions(phone="13812345678", last_visit=last)
        assert "known visitor" in instructions.lower()
        assert "送货" in instructions

    def test_format_time(self):
        from visitor_agent import _format_time
        from datetime import datetime
        dt = datetime(2025, 4, 13, 14, 30)
        assert _format_time(dt) == "2025-04-13 14:30"


def _judge_llm() -> llm.LLM:
    return inference.LLM(model="openai/gpt-4.1-mini")


@pytest.mark.asyncio
async def test_greeting_collects_plate_and_company():
    """Agent greets and collects plate + company in one turn."""
    with (
        _judge_llm() as judge_llm,
        AgentSession() as session,
    ):
        agent = VisitorAgent()
        await session.start(agent)

        result = await session.run(user_input="沪A12345，来蓝色鲸鱼科技送货的")

        await (
            result.expect.next_event()
            .is_message(role="assistant")
            .judge(
                judge_llm,
                intent=textwrap.dedent(
                    """\
                    The agent responds briefly and naturally in Chinese.
                    It acknowledges the plate number and company/purpose.
                    It does NOT ask for all fields one by one.
                    The response is short (1-3 sentences).
                    """
                ),
            )
        )


@pytest.mark.asyncio
async def test_agent_short_response():
    """Agent should give short responses, not verbose ones."""
    with (
        _judge_llm() as judge_llm,
        AgentSession() as session,
    ):
        agent = VisitorAgent()
        await session.start(agent)

        result = await session.run(user_input="沪A12345")

        await (
            result.expect.next_event()
            .is_message(role="assistant")
            .judge(
                judge_llm,
                intent=textwrap.dedent(
                    """\
                    The agent response is SHORT — 1 to 3 sentences.
                    It asks for the next piece of information.
                    It does NOT read back the plate number in detail.
                    """
                ),
            )
        )


@pytest.mark.asyncio
async def test_collects_phone_after_initial_info():
    """After collecting basic info, agent should ask for phone number."""
    with (
        _judge_llm() as judge_llm,
        AgentSession() as session,
    ):
        agent = VisitorAgent()
        await session.start(agent)

        result = await session.run(
            user_input="沪B22222，来腾讯大厦拜访李总"
        )

        await (
            result.expect.next_event()
            .is_message(role="assistant")
            .judge(
                judge_llm,
                intent=textwrap.dedent(
                    """\
                    The agent acknowledges the visit and asks for the phone number.
                    The response is brief and natural in Chinese.
                    """
                ),
            )
        )
