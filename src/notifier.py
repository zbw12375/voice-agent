"""WeChat push notification via PushPlus."""

import logging
from dataclasses import dataclass

import requests

logger = logging.getLogger("notifier")

PUSHPLUS_API = "https://www.pushplus.plus/send"


@dataclass
class VisitorInfo:
    plate_number: str
    target_company: str
    visitor_phone: str
    visit_purpose: str
    entry_time: str
    visitor_name: str | None = None


class PushPlusNotifier:
    def __init__(self, token: str):
        self.token = token

    def notify(self, visitor: VisitorInfo) -> bool:
        content_lines = [
            f"<h3>📞 新访客登记</h3>",
            f"<b>车牌号：</b>{visitor.plate_number}",
            f"<b>来访单位：</b>{visitor.target_company}",
            f"<b>手机号：</b>{visitor.visitor_phone}",
            f"<b>来访事由：</b>{visitor.visit_purpose}",
            f"<b>入场时间：</b>{visitor.entry_time}",
            "",
            f"<i>请确认是否放行</i>",
        ]
        content = "<br>".join(content_lines)

        try:
            resp = requests.post(
                PUSHPLUS_API,
                json={
                    "token": self.token,
                    "title": "🚗 新访客登记 - 请确认放行",
                    "content": content,
                    "template": "html",
                },
                timeout=10,
            )
            result = resp.json()
            if result.get("code") == 200:
                logger.info(f"PushPlus notification sent for {visitor.plate_number}")
                return True
            else:
                logger.error(f"PushPlus error: {result}")
                return False
        except Exception as e:
            logger.error(f"Failed to send PushPlus notification: {e}")
            return False


class WeComNotifier:
    def __init__(self, webhook_url: str):
        self.webhook_url = webhook_url

    def notify(self, visitor: VisitorInfo) -> bool:
        content_lines = [
            f"📞 **新访客登记**",
            f"**车牌号：** {visitor.plate_number}",
            f"**来访单位：** {visitor.target_company}",
            f"**手机号：** {visitor.visitor_phone}",
            f"**来访事由：** {visitor.visit_purpose}",
            f"**入场时间：** {visitor.entry_time}",
            "",
            f"*请确认是否放行*",
        ]
        content = "\n".join(content_lines)

        try:
            resp = requests.post(
                self.webhook_url,
                json={
                    "msgtype": "markdown",
                    "markdown": {"content": content},
                },
                timeout=10,
            )
            result = resp.json()
            if result.get("errcode") == 0:
                logger.info(f"WeCom notification sent for {visitor.plate_number}")
                return True
            else:
                logger.error(f"WeCom error: {result}")
                return False
        except Exception as e:
            logger.error(f"Failed to send WeCom notification: {e}")
            return False


def create_notifier() -> PushPlusNotifier | WeComNotifier:
    import os
    from dotenv import load_dotenv

    load_dotenv(".env", override=True)

    pushplus_token = os.getenv("PUSHPLUS_TOKEN")
    if pushplus_token:
        return PushPlusNotifier(pushplus_token)

    wecom_url = os.getenv("WECOM_WEBHOOK_URL")
    if wecom_url:
        return WeComNotifier(wecom_url)

    logger.warning("No notifier configured (PUSHPLUS_TOKEN or WECOM_WEBHOOK_URL)")
    return None
