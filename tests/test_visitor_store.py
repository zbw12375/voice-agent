"""Tests for the visitor store."""

import json
import os
import tempfile
from datetime import datetime, timedelta

import pytest

from visitor_store import VisitorRecord, VisitorStore


class TestVisitorStore:
    def setup_method(self):
        self.fd, self.db_path = tempfile.mkstemp(suffix=".json")
        self.store = VisitorStore(db_path=self.db_path)

    def teardown_method(self):
        os.close(self.fd)
        if os.path.exists(self.db_path):
            os.remove(self.db_path)
        lock_path = self.db_path + ".lock"
        if os.path.exists(lock_path):
            os.remove(lock_path)

    def test_add_and_retrieve(self):
        record = VisitorRecord(
            plate_number="沪A12345",
            target_company="蓝色鲸鱼科技",
            visitor_phone="13812345678",
            visit_purpose="送货",
            entry_time=datetime.now().isoformat(),
        )
        self.store.add(record)

        results = self.store.find_recent(plate_number="沪A12345")
        assert len(results) == 1
        assert results[0]["plate_number"] == "沪A12345"
        assert results[0]["target_company"] == "蓝色鲸鱼科技"

    def test_find_by_plate_excludes_old_records(self):
        now = datetime.now()
        old_time = (now - timedelta(days=60)).isoformat()
        recent_time = (now - timedelta(days=5)).isoformat()

        self.store._save([
            {"plate_number": "沪B11111", "target_company": "A公司", "visitor_phone": "1", "visit_purpose": "x", "entry_time": old_time},
            {"plate_number": "沪B11111", "target_company": "B公司", "visitor_phone": "2", "visit_purpose": "y", "entry_time": recent_time},
        ])

        results = self.store.find_recent(plate_number="沪B11111", days=30)
        assert len(results) == 1
        assert results[0]["target_company"] == "B公司"

    def test_plate_number_normalized(self):
        record = VisitorRecord(
            plate_number="沪A12345",
            target_company="公司",
            visitor_phone="1",
            visit_purpose="x",
            entry_time=datetime.now().isoformat(),
        )
        self.store.add(record)

        results = self.store.find_recent(plate_number="沪 A 12345")
        assert len(results) == 1

    def test_get_last_visit(self):
        now = datetime.now()
        self.store._save([
            {
                "plate_number": "沪C11111",
                "target_company": "A公司",
                "visitor_phone": "13900001111",
                "visit_purpose": "送货",
                "entry_time": (now - timedelta(days=10)).isoformat(),
            },
            {
                "plate_number": "沪C11111",
                "target_company": "B公司",
                "visitor_phone": "13900001111",
                "visit_purpose": "拜访",
                "entry_time": (now - timedelta(days=2)).isoformat(),
            },
        ])

        last = self.store.get_last_visit("沪C11111", "13900001111")
        assert last is not None
        assert last["target_company"] == "B公司"
        assert last["visit_purpose"] == "拜访"

    def test_get_weekly_stats(self):
        now = datetime.now()
        self.store._save([
            {
                "plate_number": "沪D11111",
                "target_company": "A公司",
                "visitor_phone": "1",
                "visit_purpose": "x",
                "entry_time": (now - timedelta(days=3)).isoformat(),
            },
            {
                "plate_number": "沪D22222",
                "target_company": "B公司",
                "visitor_phone": "2",
                "visit_purpose": "y",
                "entry_time": (now - timedelta(days=10)).isoformat(),
            },
        ])

        stats = self.store.get_weekly_stats()
        assert stats["total_this_week"] == 1

    def test_empty_store(self):
        results = self.store.find_recent()
        assert results == []

    def test_visitor_name_optional(self):
        record = VisitorRecord(
            plate_number="沪E11111",
            target_company="A公司",
            visitor_phone="1",
            visit_purpose="x",
            entry_time=datetime.now().isoformat(),
            visitor_name=None,
        )
        self.store.add(record)
        results = self.store.find_recent(plate_number="沪E11111")
        assert results[0].get("visitor_name") is None
