"""Tests for the notifier module."""

import pytest
from unittest.mock import patch, MagicMock

from notifier import VisitorInfo, PushPlusNotifier, WeComNotifier, create_notifier


class TestPushPlusNotifier:
    def test_notify_success(self):
        notifier = PushPlusNotifier(token="test_token")
        visitor = VisitorInfo(
            plate_number="沪A12345",
            target_company="蓝色鲸鱼科技",
            visitor_phone="13812345678",
            visit_purpose="送货",
            entry_time="2025-04-13 14:30",
        )

        with patch("notifier.requests.post") as mock_post:
            mock_response = MagicMock()
            mock_response.json.return_value = {"code": 200, "msg": "success"}
            mock_post.return_value = mock_response

            result = notifier.notify(visitor)

            assert result is True
            mock_post.assert_called_once()
            call_kwargs = mock_post.call_args.kwargs
            assert call_kwargs["json"]["token"] == "test_token"
            assert call_kwargs["json"]["template"] == "html"
            assert "沪A12345" in call_kwargs["json"]["content"]

    def test_notify_failure(self):
        notifier = PushPlusNotifier(token="test_token")
        visitor = VisitorInfo(
            plate_number="沪B11111",
            target_company="A公司",
            visitor_phone="13900000000",
            visit_purpose="拜访",
            entry_time="2025-04-13 15:00",
        )

        with patch("notifier.requests.post") as mock_post:
            mock_response = MagicMock()
            mock_response.json.return_value = {"code": 400, "msg": "error"}
            mock_post.return_value = mock_response

            result = notifier.notify(visitor)
            assert result is False

    def test_notify_network_error(self):
        notifier = PushPlusNotifier(token="test_token")
        visitor = VisitorInfo(
            plate_number="沪C11111",
            target_company="B公司",
            visitor_phone="13900000001",
            visit_purpose="面试",
            entry_time="2025-04-13 16:00",
        )

        with patch("notifier.requests.post") as mock_post:
            mock_post.side_effect = Exception("Network error")
            result = notifier.notify(visitor)
            assert result is False


class TestWeComNotifier:
    def test_notify_success(self):
        notifier = WeComNotifier(webhook_url="https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=TESTKEY")
        visitor = VisitorInfo(
            plate_number="沪A12345",
            target_company="蓝色鲸鱼科技",
            visitor_phone="13812345678",
            visit_purpose="送货",
            entry_time="2025-04-13 14:30",
        )

        with patch("notifier.requests.post") as mock_post:
            mock_response = MagicMock()
            mock_response.json.return_value = {"errcode": 0, "errmsg": "ok"}
            mock_post.return_value = mock_response

            result = notifier.notify(visitor)

            assert result is True
            call_kwargs = mock_post.call_args.kwargs
            assert call_kwargs["json"]["msgtype"] == "markdown"

    def test_notify_failure(self):
        notifier = WeComNotifier(webhook_url="https://example.com/webhook")
        visitor = VisitorInfo(
            plate_number="沪D11111",
            target_company="C公司",
            visitor_phone="13900000002",
            visit_purpose="送货",
            entry_time="2025-04-13 17:00",
        )

        with patch("notifier.requests.post") as mock_post:
            mock_response = MagicMock()
            mock_response.json.return_value = {"errcode": 400, "errmsg": "error"}
            mock_post.return_value = mock_response

            result = notifier.notify(visitor)
            assert result is False


class TestCreateNotifier:
    def test_create_pushplus_notifier(self):
        with patch.dict("os.environ", {"PUSHPLUS_TOKEN": "my_pushplus_token"}, clear=True):
            with patch("dotenv.load_dotenv"):
                from notifier import create_notifier
                notifier = create_notifier()
                assert isinstance(notifier, PushPlusNotifier)
                assert notifier.token == "my_pushplus_token"

    def test_create_wecom_notifier(self):
        with patch.dict("os.environ", {"WECOM_WEBHOOK_URL": "https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=ABC"}, clear=True):
            with patch("dotenv.load_dotenv"):
                from notifier import create_notifier
                notifier = create_notifier()
                assert isinstance(notifier, WeComNotifier)

    def test_create_no_notifier(self):
        with patch.dict("os.environ", {}, clear=True):
            with patch("dotenv.load_dotenv"):
                from notifier import create_notifier
                notifier = create_notifier()
                assert notifier is None
