"""Tests for Session.save_trajectory / load_trajectory."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from caw.agent import Session
from caw.faststats import FastStats
from caw.models import TextBlock, Trajectory, Turn, UsageLimit, UsageStats


def _make_trajectory() -> Trajectory:
    """Build a minimal in-memory trajectory for testing."""
    turn = Turn(
        input="What is 2+2?",
        output=[TextBlock(text="4")],
        usage=UsageStats(input_tokens=10, output_tokens=5),
        duration_ms=100,
    )
    return Trajectory(
        agent="test",
        model="test-model",
        session_id="test-session",
        created_at="2025-01-01T00:00:00Z",
        turns=[turn],
        usage=UsageStats(input_tokens=10, output_tokens=5),
        duration_ms=100,
    )


class TestSaveTrajectory:
    def test_writes_valid_json(self, tmp_path):
        traj = _make_trajectory()
        session = Session._from_trajectory(traj)

        out = tmp_path / "traj.json"
        session.save_trajectory(out)

        data = json.loads(out.read_text())
        assert data["agent"] == "test"
        assert data["model"] == "test-model"
        assert len(data["turns"]) == 1

    def test_creates_parent_dirs(self, tmp_path):
        traj = _make_trajectory()
        session = Session._from_trajectory(traj)

        out = tmp_path / "a" / "b" / "traj.json"
        session.save_trajectory(out)
        assert out.exists()


class TestLoadTrajectory:
    def test_round_trip(self, tmp_path):
        traj = _make_trajectory()
        session = Session._from_trajectory(traj)

        out = tmp_path / "traj.json"
        session.save_trajectory(out)

        loaded = Session.load_trajectory(out)
        assert loaded.trajectory.agent == "test"
        assert loaded.trajectory.model == "test-model"
        assert loaded.trajectory.session_id == "test-session"
        assert len(loaded.trajectory.turns) == 1
        assert loaded.trajectory.turns[0].input == "What is 2+2?"

    def test_loaded_session_is_readonly(self, tmp_path):
        traj = _make_trajectory()
        session = Session._from_trajectory(traj)

        out = tmp_path / "traj.json"
        session.save_trajectory(out)

        loaded = Session.load_trajectory(out)
        assert loaded._readonly is True

    def test_send_raises_on_loaded_session(self, tmp_path):
        traj = _make_trajectory()
        session = Session._from_trajectory(traj)

        out = tmp_path / "traj.json"
        session.save_trajectory(out)

        loaded = Session.load_trajectory(out)
        with pytest.raises(RuntimeError, match="Cannot send messages on a loaded session"):
            loaded.send("hello")

    def test_end_raises_on_loaded_session(self, tmp_path):
        traj = _make_trajectory()
        session = Session._from_trajectory(traj)

        out = tmp_path / "traj.json"
        session.save_trajectory(out)

        loaded = Session.load_trajectory(out)
        with pytest.raises(RuntimeError, match="Cannot send messages on a loaded session"):
            loaded.end()


class TestUsageLimitFields:
    """The three fields that tell a weekly limit from a session one survive a
    round trip, and a record written before they existed loads with honest
    defaults rather than a reconstruction."""

    _WEEKLY = UsageLimit(
        wait_seconds=4 * 24 * 3600 + 65 * 60,
        retry_at="2026-09-17T11:05:00+00:00",
        provider="claude_code",
        raw="You've hit your weekly limit · resets Sep 17, 11am (UTC)",
        kind="weekly",
        timing_source="parsed",
        resets_at="2026-09-17T11:00:00+00:00",
    )

    def test_kind_timing_source_and_resets_at_round_trip(self, tmp_path):
        traj = _make_trajectory()
        traj.turns[0].usage_limit = self._WEEKLY
        out = tmp_path / "traj.json"
        Session._from_trajectory(traj).save_trajectory(out)

        back = Session.load_trajectory(out).trajectory.turns[0].usage_limit
        assert back == self._WEEKLY
        written = json.loads(out.read_text())["turns"][0]["usage_limit"]
        assert written["kind"] == "weekly"
        assert written["timing_source"] == "parsed"
        assert written["resets_at"] == "2026-09-17T11:00:00+00:00"

    def test_a_record_written_before_the_fields_existed_loads_with_defaults(self, tmp_path):
        data = _make_trajectory().to_dict()
        data["turns"][0]["usage_limit"] = {
            "wait_seconds": 3600,
            "retry_at": "2026-09-10T20:00:00+00:00",
            "provider": "claude_code",
            "raw": "You've hit your weekly limit · resets Sep 17, 11am (UTC)",
        }
        out = tmp_path / "old.json"
        out.write_text(json.dumps(data))

        limit = Session.load_trajectory(out).trajectory.turns[0].usage_limit
        assert limit.wait_seconds == 3600
        assert limit.kind == "unknown", "never back-inferred from raw: a reader could not tell a guess from a record"
        assert limit.timing_source == "estimated"
        assert limit.resets_at == ""

    def test_a_clean_turn_serialises_exactly_as_before(self):
        turn_dict = _make_trajectory().to_dict()["turns"][0]
        assert set(turn_dict) == {"input", "output", "usage", "duration_ms"}

    def test_faststats_reports_usage_limited_without_reading_the_new_fields(self, tmp_path):
        traj = _make_trajectory()
        traj.completed_at = "2025-01-01T01:00:00Z"
        traj.usage_limited = True
        traj.turns[0].usage_limit = self._WEEKLY
        path = tmp_path / "trajectory.json"
        path.write_text(json.dumps(traj.to_dict(), indent=2) + "\n")

        # The head/tail fast path must answer on its own; a fallback to the full
        # parse would mean the new keys disturbed the layout it reads.
        with patch("caw.faststats.Trajectory.from_dict", side_effect=AssertionError("fell back to a full parse")):
            stats = FastStats.from_path(path)
        assert stats is not None
        assert stats.usage_limited is True
