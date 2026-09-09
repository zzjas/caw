"""The stream does not end at the first ``result``: reading past a turn boundary.

A ``result`` event ends a *turn*, not the CLI's session.  With native ``Agent``
subagents in the background the CLI takes further turns — a subagent finishing
wakes the main thread — and emits a ``result`` for each, flushing them together
before it exits.  Stopping at the first left those turns' accounting on the
floor and SIGKILLed a CLI that was about to exit on its own, mid-way through
writing the subagent transcripts the harvest later reads.

The shapes below are from real ``claude`` 2.1.251 runs: the three results of a
two-agent fan-out all restate the same session totals (949 output tokens,
$0.036063) while their per-turn ``usage`` differs (449 / 81 / 91).
"""

from __future__ import annotations

import io
import json
import subprocess
import threading

import pytest

from caw.providers import claude_code
from caw.providers.claude_code import ClaudeCodeSession

# ---------------------------------------------------------------------------
# A fake CLI: a line source that can end, stall, or hold the pipe open
# ---------------------------------------------------------------------------


class _Stdout:
    """Yield lines, then EOF — or block, the way a descendant holding the pipe does."""

    def __init__(self, lines: list[str], *, eof: bool = True) -> None:
        self._lines = list(lines)
        self._eof = eof
        self.released = threading.Event()

    def __iter__(self):
        return self

    def __next__(self) -> str:
        if self._lines:
            return self._lines.pop(0)
        if not self._eof:
            self.released.wait()  # a held pipe: no EOF until the test lets go
        raise StopIteration


class _Proc:
    """The parts of ``Popen`` the streaming read touches."""

    def __init__(self, stdout: _Stdout, *, alive: bool) -> None:
        self.pid = 424242
        self.stdin = io.StringIO()
        self.stdout = stdout
        self.stderr = io.StringIO("")
        self._alive = alive
        self.returncode = None if alive else 0

    def poll(self):
        return None if self._alive else 0

    def wait(self, timeout=None):
        return self.returncode


def _event(**fields) -> str:
    return json.dumps(fields) + "\n"


def _result(
    *, out: int, total: int = 949, cost: float = 0.036063, num_turns: int = 1, model_usage: bool = True, **fields
) -> str:
    """One ``result`` event.

    ``out`` is that turn's main thread alone (the per-turn ``usage`` scope);
    ``total`` and ``cost`` are the session's running totals, which every result
    of an invocation restates identically — the property the fold has to respect.
    """
    event = {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "num_turns": num_turns,
        "duration_ms": 1000,
        "usage": {"input_tokens": 2, "output_tokens": out, "cache_read_input_tokens": 5},
        "total_cost_usd": cost,
        "subagent_stats": {"spawned": 2, "completed": 2, "killed": {"parent": 0}},
    }
    if model_usage:
        event["modelUsage"] = {
            "claude-haiku-4-5": {
                "inputTokens": 10,
                "outputTokens": total,
                "cacheReadInputTokens": 20,
                "cacheCreationInputTokens": 0,
                "costUSD": cost,
            }
        }
    event.update(fields)
    return json.dumps(event) + "\n"


TASKS_LIVE = _event(type="system", subtype="background_tasks_changed", tasks=[{"task_id": "a1"}])
TASKS_DONE = _event(type="system", subtype="background_tasks_changed", tasks=[])
TEXT = _event(type="assistant", message={"content": [{"type": "text", "text": "done"}]})


@pytest.fixture
def cli(monkeypatch):
    """Run ``_send_once`` against a scripted stream instead of the real CLI."""
    monkeypatch.setenv("CAW_NATIVE_SUBAGENTS", "0")  # no disk harvest
    monkeypatch.setattr(claude_code, "_terminate_process_group", lambda proc, pgid=None: [])

    streams: list[_Stdout] = []

    def run(lines: list[str], *, alive: bool = False, eof: bool = True) -> tuple[ClaudeCodeSession, object]:
        stdout = _Stdout(lines, eof=eof)
        streams.append(stdout)
        monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: _Proc(stdout, alive=alive))
        session = ClaudeCodeSession(mcp_servers=[])
        return session, session._send_once("go")

    yield run
    for stream in streams:
        stream.released.set()  # let any parked pump thread finish


# ---------------------------------------------------------------------------
# Reading past the first result
# ---------------------------------------------------------------------------


def test_every_result_event_is_read_not_just_the_first(cli):
    session, turn = cli([TASKS_LIVE, TEXT, TASKS_DONE, _result(out=449, num_turns=3), _result(out=81), _result(out=91)])

    # Three turns inside one invocation, and caw saw all three.
    assert session.trajectory.metadata["cli_turns"] == 5  # 3 + 1 + 1
    assert turn.duration_ms == 3000  # summed, not the first event's alone
    assert turn.failure_reason is None


def test_restated_session_totals_are_not_billed_once_per_result(cli):
    """All three results carry the same running total; summing would treble it."""
    session, turn = cli([_result(out=449), _result(out=81), _result(out=91)])

    assert turn.usage.output_tokens == 949  # the running total, once — not 2847
    assert turn.usage.cost_usd == pytest.approx(0.036063)  # not 0.108189
    # subagent_stats restates too — folding all three would report six agents.
    assert session.trajectory.metadata["subagent_stats"]["spawned"] == 2
    assert session.trajectory.metadata["model_usage"]["claude-haiku-4-5"]["output_tokens"] == 949


def test_a_cli_without_model_usage_sums_its_per_turn_figures(cli):
    """The fallback scope is per turn, so there the earlier turns must be added."""
    _, turn = cli(
        [_result(out=449, model_usage=False), _result(out=81, model_usage=False), _result(out=91, model_usage=False)]
    )

    assert turn.usage.output_tokens == 621  # 449 + 81 + 91
    assert turn.usage.cost_usd == pytest.approx(0.036063)  # cumulative either way


def test_one_result_is_unchanged_by_any_of_this(cli):
    """The overwhelmingly common turn must record exactly what it always did."""
    session, turn = cli([TEXT, _result(out=311, total=311, cost=0.05)])

    assert (turn.usage.output_tokens, turn.usage.cost_usd) == (311, 0.05)
    assert turn.duration_ms == 1000
    assert "cli_turns" not in session.trajectory.metadata
    assert "truncated_turns" not in session.trajectory.metadata


def test_a_failure_in_a_later_turn_is_not_hidden_by_an_earlier_clean_one(cli):
    session, _ = cli([_result(out=449), _result(out=81, is_error=True, subtype="error_during_execution")])

    assert session._last_is_error is True
    assert session._last_subtype == "error_during_execution"


# ---------------------------------------------------------------------------
# Staying bounded: the pipe-wedge hazard the early break existed for
# ---------------------------------------------------------------------------


def test_a_descendant_holding_the_pipe_after_the_cli_exits_does_not_wedge(cli, monkeypatch):
    """No EOF ever comes. The CLI is gone, so the turn ends anyway — and cleanly."""
    monkeypatch.setattr(claude_code, "_DRAIN_AFTER_EXIT_SECONDS", 0.2)

    _, turn = cli([TEXT, _result(out=311, total=311, cost=0.05)], alive=False, eof=False)

    assert turn.result == "done"
    assert turn.failure_reason is None  # the CLI finished its own work first


def test_a_still_running_cli_that_goes_silent_is_cut_off_and_says_so(cli, monkeypatch):
    """The one case that is a real truncation — and it must not look like a clean turn."""
    monkeypatch.setenv(claude_code.CAW_CLAUDE_DRAIN_IDLE, "0.3")

    session, turn = cli([TASKS_LIVE, _result(out=311, total=311, cost=0.05)], alive=True, eof=False)

    assert turn.failed
    assert "cut off while claude was still running" in turn.failure_reason
    assert session.trajectory.metadata["truncated_turns"] == 1


def test_the_settle_window_applies_when_nothing_is_outstanding(cli, monkeypatch):
    """With no live tasks the CLI is only on its way out, so the wait is short."""
    monkeypatch.setattr(claude_code, "_DRAIN_SETTLE_SECONDS", 0.3)
    monkeypatch.setenv(claude_code.CAW_CLAUDE_DRAIN_IDLE, "600")

    session, turn = cli([TASKS_DONE, _result(out=311, total=311, cost=0.05)], alive=True, eof=False)

    assert turn.failed  # cut at the settle window, not the 600s idle limit
    assert session._drain_silence_limit() == 0.3


def test_a_stream_that_never_reports_a_result_still_reads_to_eof(cli):
    """Unchanged path: no result event means the process ended on its own."""
    _, turn = cli([TEXT])

    assert turn.result == "done"
    assert turn.usage.output_tokens == 0
