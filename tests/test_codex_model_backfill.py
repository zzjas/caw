"""Tests for reading back the model codex actually ran.

`codex exec --json` never names the model in its event stream, so a session
started without an explicit `-m` used to record an empty model and price every
turn at $0. The model is recoverable from codex's own rollout log, which writes
a `turn_context` event per turn.
"""

from __future__ import annotations

import json
from datetime import datetime

import pytest

from caw.providers.codex import CodexSession, _find_rollout, _rollout_model

THREAD_ID = "01a086e6-5521-7972-9ca0-2a6797eab4ce"

# gpt-5.3-codex has baked pricing, so a detected model yields a nonzero cost.
MODEL = "gpt-5.3-codex"


def _write_rollout(codex_home, thread_id: str = THREAD_ID, *, model: str | None = MODEL, day: str | None = None):
    """Write a rollout log where codex would put it; return its path."""
    day = day or datetime.now().strftime("%Y/%m/%d")
    directory = codex_home / "sessions" / day
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"rollout-2026-09-09T11-00-37-{thread_id}.jsonl"

    lines = [
        {"type": "session_meta", "payload": {"session_id": thread_id, "cwd": "/tmp", "model_provider": "openai"}},
        {"type": "event_msg", "payload": {"model_context_window": 258400}},
    ]
    if model is not None:
        lines.append({"type": "turn_context", "payload": {"model": model, "effort": "xhigh", "summary": "auto"}})
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    return path


@pytest.fixture
def codex_home(tmp_path, monkeypatch):
    """Point CODEX_HOME at a throwaway dir so no test reads the real ~/.codex."""
    home = tmp_path / "codex"
    home.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(home))
    return home


def _completed(input_tokens=33534, cached=16256, output=182):
    return {
        "type": "turn.completed",
        "usage": {
            "input_tokens": input_tokens,
            "cached_input_tokens": cached,
            "cache_write_input_tokens": 0,
            "output_tokens": output,
            "reasoning_output_tokens": 0,
        },
    }


def _session(**kwargs) -> CodexSession:
    session = CodexSession(mcp_servers=[], **kwargs)
    session._thread_id = THREAD_ID
    return session


class TestRolloutLookup:
    def test_finds_todays_rollout(self, codex_home):
        path = _write_rollout(codex_home)
        assert _find_rollout(THREAD_ID) == path

    def test_finds_a_rollout_from_an_earlier_day(self, codex_home):
        # A session resumed across midnight, or a trajectory read back later.
        path = _write_rollout(codex_home, day="2026/01/02")
        assert _find_rollout(THREAD_ID) == path

    def test_unknown_thread_returns_none(self, codex_home):
        _write_rollout(codex_home)
        assert _find_rollout("no-such-thread") is None

    def test_missing_sessions_dir_returns_none(self, codex_home):
        assert _find_rollout(THREAD_ID) is None

    def test_empty_thread_id_returns_none(self, codex_home):
        _write_rollout(codex_home)
        assert _find_rollout("") is None

    def test_reads_the_model_from_turn_context(self, codex_home):
        assert _rollout_model(_write_rollout(codex_home)) == MODEL

    def test_rollout_without_a_model_returns_none(self, codex_home):
        assert _rollout_model(_write_rollout(codex_home, model=None)) is None

    def test_malformed_lines_are_skipped(self, codex_home):
        path = _write_rollout(codex_home)
        path.write_text('{"type": "turn_context", "payload": {"mo\n' + path.read_text())
        assert _rollout_model(path) == MODEL


class TestModelBackfill:
    def test_usage_is_priced_with_the_detected_model(self, codex_home):
        from caw.pricing import compute_cost

        _write_rollout(codex_home)
        session = _session()

        usage = session._process_event(_completed(), blocks=[], tool_blocks={}, display=None)

        assert usage.cost_usd == compute_cost("codex", MODEL, usage)
        assert usage.cost_usd > 0

    def test_trajectory_records_the_detected_model(self, codex_home):
        _write_rollout(codex_home)
        assert _session().trajectory.model == MODEL

    def test_an_explicit_model_wins_over_the_rollout(self, codex_home):
        _write_rollout(codex_home)
        assert _session(model="gpt-5.2-codex").trajectory.model == "gpt-5.2-codex"

    def test_no_rollout_leaves_the_model_empty(self, codex_home):
        session = _session()

        usage = session._process_event(_completed(), blocks=[], tool_blocks={}, display=None)

        assert session.trajectory.model == ""
        assert usage.cost_usd == 0.0

    def test_the_lookup_runs_once_per_session(self, codex_home, monkeypatch):
        import caw.providers.codex as codex_module

        _write_rollout(codex_home)
        calls = []
        real = codex_module._find_rollout
        monkeypatch.setattr(codex_module, "_find_rollout", lambda tid: calls.append(tid) or real(tid))

        session = _session()
        for _ in range(3):
            session._process_event(_completed(), blocks=[], tool_blocks={}, display=None)
        session.trajectory  # noqa: B018 — the property triggers a lookup too

        assert calls == [THREAD_ID]

    def test_a_failed_lookup_is_not_retried(self, codex_home, monkeypatch):
        import caw.providers.codex as codex_module

        calls = []
        monkeypatch.setattr(codex_module, "_find_rollout", lambda tid: calls.append(tid) or None)

        session = _session()
        for _ in range(3):
            session._process_event(_completed(), blocks=[], tool_blocks={}, display=None)

        assert calls == [THREAD_ID]

    def test_no_lookup_before_a_thread_id_exists(self, codex_home, monkeypatch):
        import caw.providers.codex as codex_module

        monkeypatch.setattr(codex_module, "_find_rollout", lambda tid: pytest.fail("looked up without a thread id"))

        session = CodexSession(mcp_servers=[])  # no thread.started seen yet

        assert session.trajectory.model == ""
