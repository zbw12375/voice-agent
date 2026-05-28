"""Visitor record persistence using a simple JSON file."""

import json
import logging
import platform
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

if platform.system() == "Windows":
    import msvcrt
else:
    import fcntl

logger = logging.getLogger("visitor_store")


@dataclass
class VisitorRecord:
    plate_number: str
    target_company: str
    visitor_phone: str
    visit_purpose: str
    entry_time: str
    visitor_name: Optional[str] = None


class VisitorStore:
    def __init__(self, db_path: str = "visitor_records.json"):
        self.db_path: Path = Path(db_path)
        self._lock_path = Path(str(db_path) + ".lock")

    def _acquire_lock(self):
        self._lock_file = open(self._lock_path, "w")
        if platform.system() == "Windows":
            msvcrt.locking(self._lock_file.fileno(), msvcrt.LK_LOCK, 1)
        else:
            fcntl.flock(self._lock_file.fileno(), fcntl.LOCK_EX)

    def _release_lock(self):
        if platform.system() == "Windows":
            msvcrt.locking(self._lock_file.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(self._lock_file.fileno(), fcntl.LOCK_UN)
        self._lock_file.close()

    def _load(self) -> list[dict]:
        if self.db_path.exists():
            try:
                with open(self.db_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError) as e:
                logger.warning(f"Failed to load visitor store: {e}")
                return []
        return []

    def _save(self, records: list[dict]):
        self._acquire_lock()
        try:
            with open(self.db_path, "w", encoding="utf-8") as f:
                json.dump(records, f, ensure_ascii=False, indent=2)
        finally:
            self._release_lock()

    def add(self, record: VisitorRecord):
        records = self._load()
        records.append(asdict(record))
        self._save(records)
        logger.info(f"Visitor record added: {record.plate_number}")

    def find_recent(
        self,
        plate_number: Optional[str] = None,
        visitor_phone: Optional[str] = None,
        days: int = 30,
    ) -> list[dict]:
        cutoff = (datetime.now() - timedelta(days=days)).isoformat()
        all_records = self._load()
        return [
            r
            for r in all_records
            if r.get("entry_time", "") > cutoff
            and (
                plate_number is None
                or r.get("plate_number", "").replace(" ", "") == plate_number.replace(" ", "")
            )
            and (visitor_phone is None or r.get("visitor_phone") == visitor_phone)
        ]

    def find_by_plate(self, plate_number: str, days: int = 90) -> list[dict]:
        return self.find_recent(plate_number=plate_number, days=days)

    def get_last_visit(self, plate_number: str, visitor_phone: str) -> Optional[dict]:
        matches = self.find_recent(
            plate_number=plate_number, visitor_phone=visitor_phone, days=90
        )
        if matches:
            return matches[-1]
        return None

    def get_weekly_stats(self) -> dict:
        records = self._load()
        now = datetime.now()
        week_ago = now - timedelta(days=7)
        week_records = [
            r for r in records if datetime.fromisoformat(r["entry_time"]) > week_ago
        ]
        return {
            "total_this_week": len(week_records),
            "records": week_records,
        }
