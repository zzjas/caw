"""Claude Code provider — wraps the ``claude`` CLI in stream-json mode."""

from __future__ import annotations

import atexit
import json
import logging
import os
import queue
import re
import signal
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone, tzinfo
from typing import Any

from caw.display import Display, get_global_display
from caw.logger import (
    AgentLogger,
    log_metadata,
    log_text,
    log_thinking,
    log_tool_call,
    log_tool_result,
    log_turn_end,
    log_user_message,
)
from caw.models import (
    ContentBlock,
    InteractiveResult,
    LimitKind,
    MCPServer,
    ModelTier,
    TextBlock,
    ThinkingBlock,
    TimingSource,
    ToolGroup,
    ToolUse,
    Trajectory,
    Turn,
    UsageLimit,
    UsageStats,
)
from caw.provider import Provider, ProviderSession
from caw.providers.claude_transcript import (
    allocate_cost,
    load_native_subagents,
    server_tool_results,
    server_tool_use,
    web_tool_details,
)

# -- Tool group → Claude Code tool name mapping --------------------------------

_TOOL_GROUP_MAP: dict[ToolGroup, list[str]] = {
    ToolGroup.READER: ["Read", "Glob", "Grep"],
    ToolGroup.WRITER: ["Write", "Edit", "NotebookEdit"],
    ToolGroup.EXEC: ["Bash"],
    ToolGroup.WEB: ["WebFetch", "WebSearch"],
    ToolGroup.PARALLEL: ["Task", "TaskOutput", "TaskStop"],
    ToolGroup.INTERACTION: ["AskUserQuestion"],
}

# -- Failed-turn detection ----------------------------------------------------
#
# A request that fails inside the claude CLI — API timeout, HTTP error, aborted
# stream — does not make the CLI exit non-zero. It is reported in two places,
# and neither used to be read here:
#
#   * the ``result`` event carries ``is_error: true`` and an ``error_*``
#     ``subtype`` (with ``terminal_reason`` e.g. ``aborted_streaming``).  A
#     healthy turn is ``is_error: false`` / ``subtype: "success"``, so this is
#     the reliable signal;
#   * the failure text *sometimes* also arrives as an ordinary assistant
#     message — "Request timed out", "API Error: 500 ..." — and sometimes the
#     turn carries no output blocks at all.
#
# Read literally, either shape is a turn that completed, so a caller gets a
# successful Turn back for work that never happened, and a harness that marks a
# task "succeeded" on a returned trajectory marks it succeeded with nothing
# done.
#
# Observed in the wild on large Bedrock streaming requests: two consecutive
# ~58-minute turns whose only output block was "Request timed out", 0 in / 0 out
# tokens, recorded as a clean completion.
#
# So the result event's error flag is the primary signal, the known failure
# texts are a fallback for a CLI that reports the error only as assistant text,
# and a turn that keeps coming back failed raises. A stall must be a failure the
# caller can see.

#: Assistant-text prefixes the CLI uses to report a failed request.  Matched only
#: against a turn whose *entire* output is text, as a fallback for when the
#: result event does not carry the error flag.  Prefixes rather than exact
#: strings because the CLI has several wordings per failure ("Request timed
#: out", "Request timed out.", "Request timed out. Check your internet
#: connection and proxy settings").
_FAILURE_TEXT_PREFIXES = ("request timed out", "api error:")

#: How many times to re-send a turn the CLI reported as failed with no work done.
#: The CLI session is resumed, so a retry continues where the failure happened.
#: Note the CLI already retries internally with backoff before reporting, so this
#: is a second layer — hence a small number.
FAILED_TURN_RETRIES = 2


def _failure_text(turn: Turn) -> bool:
    """True when the turn's whole output is one of the CLI's failure messages.

    Requires the entire turn to be text: a turn that ran tools and then failed
    is not this, and "the build failed because the request timed out upstream"
    is a real answer, not a failure report.
    """
    texts = [b for b in turn.output if isinstance(b, TextBlock)]
    if not turn.output or len(texts) != len(turn.output):
        return False
    return "".join(b.text for b in texts).strip().lower().startswith(_FAILURE_TEXT_PREFIXES)


def _also(existing: str | None, reason: str) -> str:
    """Join a new failure reason onto one the turn already carries.

    ``_send_once`` may already have recorded that it cut the turn off; a
    CLI-reported failure on top of that is a second fact about the same turn,
    not a replacement for the first.
    """
    return f"{existing}; {reason}" if existing else reason


def _turn_failed(turn: Turn, *, is_error: bool, subtype: str) -> bool:
    """True when the CLI reported *turn* as failed, by either signal.

    Says nothing about whether re-sending is safe — see ``send``, which keeps a
    failed turn that already ran tools rather than redoing them.
    """
    return is_error or subtype.startswith("error") or _failure_text(turn)


def _has_model_usage(event: dict[str, Any]) -> bool:
    """Whether a ``result`` event carries the session-wide token breakdown."""
    model_usage = event.get("modelUsage")
    return isinstance(model_usage, dict) and bool(model_usage)


def _is_error_result(event: dict[str, Any]) -> bool:
    """Whether a ``result`` event reports its turn as failed. See ``_turn_failed``."""
    return bool(event.get("is_error")) or str(event.get("subtype") or "").startswith("error")


def _merge_counts(into: dict[str, Any], src: dict[str, Any]) -> None:
    """Add *src*'s numeric leaves into *into*, recursing through nested dicts.

    For rolling one ``subagent_stats`` block per turn up into a session total
    without hard-coding the CLI's key set, which grows.
    """
    for key, value in src.items():
        if isinstance(value, dict):
            _merge_counts(into.setdefault(key, {}), value)
        elif isinstance(value, bool) or not isinstance(value, (int, float)):
            into[key] = value
        else:
            into[key] = into.get(key, 0) + value


# -- Subprocess registry + atexit cleanup -------------------------------------

logger = logging.getLogger(__name__)

_active_processes: set[subprocess.Popen] = set()
_process_lock = threading.Lock()


def _register_process(proc: subprocess.Popen) -> None:
    with _process_lock:
        _active_processes.add(proc)


def _unregister_process(proc: subprocess.Popen) -> None:
    with _process_lock:
        _active_processes.discard(proc)


def _group_descendants(pgid: int, leader_pid: int) -> list[tuple[int, str]]:
    """Best-effort (Linux): live processes in group ``pgid`` other than the leader.

    Returns ``(pid, cmdline)`` tuples. Used for diagnostics: after a turn
    completes, any process here is a descendant the agent left running (e.g. a
    shell it backgrounded via its Bash tool) that would otherwise hold our
    stdout/stderr pipes open and wedge the streaming read.
    """
    found: list[tuple[int, str]] = []
    try:
        entries = [d for d in os.listdir("/proc") if d.isdigit()]
    except OSError:
        return found
    for pid_s in entries:
        pid = int(pid_s)
        if pid == leader_pid:
            continue
        try:
            with open(f"/proc/{pid_s}/stat", "rb") as f:
                stat = f.read().decode("latin-1")
            # Fields after the (parenthesised, possibly space-containing) comm:
            # state, ppid, pgrp, ...  -> pgrp is index 2.
            pgrp = int(stat[stat.rfind(")") + 2 :].split()[2])
        except (OSError, ValueError, IndexError):
            continue
        if pgrp == pgid:
            cmd = ""
            try:
                with open(f"/proc/{pid_s}/cmdline", "rb") as f:
                    cmd = f.read().decode("latin-1").replace("\x00", " ").strip()
            except OSError:
                pass
            found.append((pid, cmd[:160]))
    return found


def _terminate_process_group(proc: subprocess.Popen, pgid: int | None = None) -> list[tuple[int, str]]:
    """SIGTERM then SIGKILL ``proc``'s whole process group; return its descendants.

    ``proc`` must be started with ``start_new_session=True`` (its own group
    leader). Killing the *group* — not just the leader — reaps any descendant the
    agent left behind so it can't keep our pipes open and wedge the read.
    Time-bounded, never blocks indefinitely. The returned list is a diagnostic
    snapshot taken before the signals, i.e. who was still alive at teardown.

    Pass *pgid* explicitly when the leader may already have been reaped: a
    ``wait()``/``poll()`` that collected it makes ``getpgid`` fail, and the
    surviving descendants would then never be signalled. ``start_new_session``
    makes the leader its own group leader, so the group id is just ``proc.pid``.
    """
    if pgid is None:
        try:
            pgid = os.getpgid(proc.pid)
        except (ProcessLookupError, OSError):
            return []
    descendants = _group_descendants(pgid, proc.pid)
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pgid, sig)
        except (ProcessLookupError, OSError):
            break
        try:
            proc.wait(timeout=2)
            break
        except subprocess.TimeoutExpired:
            continue
    try:
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        pass
    return descendants


def _cleanup_processes() -> None:
    """Kill all tracked subprocess groups at interpreter exit."""
    with _process_lock:
        procs = list(_active_processes)
    for proc in procs:
        try:
            _terminate_process_group(proc)
        except OSError:
            pass


atexit.register(_cleanup_processes)


# -- stderr drain -------------------------------------------------------------

#: Characters of a child's stderr kept for the early-exit error message. The
#: drain reads *everything* -- that is the whole point; this caps only what we
#: hold on to, tail-first, because a crash message is at the end.
_STDERR_KEEP = 64 * 1024


class _StderrDrain:
    """Read a child's stderr on a thread for the life of one turn.

    Every provider here wants stderr for exactly one thing: the text in the
    ``RuntimeError`` raised when the CLI exits early. The obvious way to get it
    is to read stderr once the stdout loop has ended -- and that deadlocks. A
    pipe holds ~64 KiB, so a child that writes more than that before we are
    done with stdout blocks in ``write()``, while we block reading a stdout it
    can no longer produce. Neither side moves again, at zero CPU, with nothing
    above us that times out.

    Not hypothetical: a codex CLI too old for the model it was handed failed to
    parse the server's model catalog and logged the whole ~140 KB response body
    as one stderr line before its first API call. The turn hung for 52 minutes
    until the pipe was drained from outside, whereupon the real answer -- an
    HTTP 400 naming the CLI version -- arrived in seconds.

    Draining concurrently is the fix: the buffer never fills, so the child is
    never blocked on us, and what it wrote is still there to quote.
    """

    def __init__(self, proc: subprocess.Popen) -> None:
        self._stream = proc.stderr
        self._lock = threading.Lock()
        self._chunks: list[str] = []
        self._kept = 0
        self._dropped = 0
        self._thread: threading.Thread | None = None
        if self._stream is None:
            return
        # Nothing but ``stderr`` is required of *proc* -- the pid only names the
        # thread, so a test double without one still gets a drain.
        self._thread = threading.Thread(
            target=self._run,
            name=f"caw-stderr-drain-{getattr(proc, 'pid', '?')}",
            daemon=True,
        )
        self._thread.start()

    def _run(self) -> None:
        try:
            while True:
                chunk = self._stream.read(8192)  # type: ignore[union-attr]
                if not chunk:
                    return
                with self._lock:
                    self._chunks.append(chunk)
                    self._kept += len(chunk)
                    # Drop whole chunks off the front while the rest still
                    # covers the cap, so the tail is never truncated.
                    while len(self._chunks) > 1 and self._kept - len(self._chunks[0]) >= _STDERR_KEEP:
                        gone = self._chunks.pop(0)
                        self._kept -= len(gone)
                        self._dropped += len(gone)
        except (OSError, ValueError):
            # Pipe closed under us by teardown -- keep whatever we have.
            return

    def text(self, timeout: float = 1.0) -> str:
        """What the child wrote to stderr, tail-capped. Never blocks for long.

        The join is bounded because a descendant that inherited the pipe can
        hold it open past the CLI's own exit -- the hazard
        ``_terminate_process_group`` exists for. A slightly short error message
        beats hanging on one.
        """
        if self._thread is not None:
            self._thread.join(timeout)
        with self._lock:
            body = "".join(self._chunks)
            dropped = self._dropped
        if dropped:
            return f"[... {dropped} earlier character(s) of stderr dropped ...]\n{body}"
        return body


# -- stdout pump: reading past a turn boundary, bounded -----------------------
#
# A ``result`` event ends a *turn*, not the CLI's session.  When the agent has
# launched native ``Agent`` subagents in the background, the CLI keeps running:
# a subagent finishing wakes the main thread, it takes another turn to read what
# came back, and each of those turns gets its own ``result``.  The CLI holds
# them and flushes them together at the end, then exits on its own.
#
# Observed on claude 2.1.251, two background agents staggered 60s apart, the
# parent told to end its turn immediately after launching them:
#
#     4.2s  task_started (x2)          |  70.5s  result   num_turns=3
#     4.5s  subagent 1 replies         |  70.5s  result   origin=task-notification
#    68.9s  subagent 2 replies         |  70.5s  result   origin=task-notification
#    70.5s  main thread's last text    |  70.7s  EOF, exit 0
#
# Stopping the read at the first of those three left two turns' accounting on
# the floor and SIGKILLed a CLI that was 0.2s from exiting cleanly -- before it
# had finished flushing its subagents' transcripts, which is what
# ``claude_transcript.load_native_subagents`` later reads.
#
# So the read continues past a ``result``.  What it must not do is block
# forever: a shell the agent backgrounded through its Bash tool inherits stdout
# and holds the pipe open after the CLI is gone, so EOF may never come.  Hence a
# pump on its own thread and a consumer that waits with a deadline -- the exit
# condition becomes "the CLI said it was done" or "the CLI is gone", with the
# clock only as a backstop.

#: Sentinel: no line arrived before the deadline.  Distinct from ``None``, which
#: the pump yields exactly once, at EOF.
_TIMED_OUT = object()

#: How often the drain wakes to re-check the CLI's liveness.
_DRAIN_POLL_SECONDS = 0.25

#: How long to keep draining after the CLI has exited.  Only reached when
#: something *other* than the CLI is holding stdout open -- i.e. exactly the
#: backgrounded-shell case -- so it needs to cover a final buffered flush and
#: nothing more.
_DRAIN_AFTER_EXIT_SECONDS = 2.0

#: Silence that ends a drain when the CLI reported no background work
#: outstanding.  It is only waiting for the process to exit; anything longer is
#: a CLI not behaving as any observed version does.
_DRAIN_SETTLE_SECONDS = 15.0

#: Silence that ends a drain while background tasks are still live.  Generous:
#: the CLI legitimately goes quiet for as long as a background agent takes, and
#: cutting it off is the bug this exists to fix.  Override with
#: ``CAW_CLAUDE_DRAIN_IDLE`` (seconds).
_DRAIN_IDLE_SECONDS = 900.0

CAW_CLAUDE_DRAIN_IDLE = "CAW_CLAUDE_DRAIN_IDLE"


def _drain_idle_limit() -> float:
    raw = os.environ.get(CAW_CLAUDE_DRAIN_IDLE, "")
    try:
        return float(raw) if raw.strip() else _DRAIN_IDLE_SECONDS
    except ValueError:
        return _DRAIN_IDLE_SECONDS


class _StdoutPump:
    """Read a child's stdout on a thread so the consumer can time-bound a wait.

    ``for line in proc.stdout`` cannot be given a deadline, and the process
    whose output it is may already be dead with the pipe held open by something
    else.  Moving the blocking read onto a daemon thread makes the consumer's
    wait interruptible without making the read itself cancellable -- which it
    isn't, and which is why the thread is a daemon.
    """

    def __init__(self, proc: subprocess.Popen) -> None:
        self._stream = proc.stdout
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        if self._stream is None:
            self._queue.put(None)
            return
        self._thread = threading.Thread(
            target=self._run,
            name=f"caw-stdout-pump-{getattr(proc, 'pid', '?')}",
            daemon=True,
        )
        self._thread.start()

    def _run(self) -> None:
        try:
            for line in self._stream:  # type: ignore[union-attr]
                self._queue.put(line)
        except (OSError, ValueError):
            # Pipe closed under us by teardown -- treat as EOF.
            pass
        finally:
            self._queue.put(None)

    def next(self, timeout: float | None = None) -> str | None | object:
        """The next line, ``None`` at EOF, or ``_TIMED_OUT`` if the wait expired.

        ``timeout=None`` blocks, which is what the read before the first
        ``result`` does: a turn may legitimately be silent for as long as its
        longest tool call, so there is no deadline to impose there.
        """
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return _TIMED_OUT


# -- Usage-limit detection ----------------------------------------------------
#
# Claude Code reports a spent quota as one line of assistant text, in two
# shapes, both observed live on one account within two days:
#
#     You've hit your session limit · resets 4:50pm (UTC)
#     You've hit your weekly limit  · resets Sep 17, 11am (UTC)
#
# The first is the rolling few-hour window and clears within hours.  The second
# is the subscription's week and may be days out.  Until the date in it was
# parsed, the weekly message fell through to the flat default below, so a
# four-day weekly limit was reported as a one-hour wait -- wrong by roughly a
# hundredfold, and in the dangerous direction: auto-wait slept an hour, resumed,
# hit the same wall, and repeated indefinitely, holding its worker slot the
# whole time, while every field it reported looked well-formed.  Hence a typed
# reading that says which limit it was and whether the timing is real.

_LIMIT_RESET_RE = re.compile(
    r"resets\s+"
    r"(?:(?P<mon>[A-Za-z]{3,9})\s+(?P<day>\d{1,2}),?\s+)?"  # "Sep 17, " -- weekly only
    r"(?P<hour>\d{1,2})(?::(?P<minute>\d{2}))?\s*(?P<ampm>am|pm)\s*"
    r"\((?P<tz>[^)]+)\)",
    re.IGNORECASE,
)
_USAGE_EXHAUSTED_RE = re.compile(r"\bout of (?:extra\s+)?usage\b", re.IGNORECASE)
_WEEKLY_RE = re.compile(r"\bweekly limit\b", re.IGNORECASE)
_SESSION_RE = re.compile(r"\bsession limit\b", re.IGNORECASE)

_MONTHS = (
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
)

#: The wait reported for a limit whose reset could not be read.  One flat
#: number for every kind, on purpose: it is a fair guess for a session limit
#: and a poor one for a weekly limit, but a fabricated multi-day wait would be
#: a worse failure than a short one the caller can see is a guess.
#: ``timing_source="estimated"`` carries that warning, and the embedder, not
#: the parser, has the context to decide what an unreadable weekly limit is
#: worth.
_DEFAULT_WAIT_MINUTES = 60

#: Added to every parsed wait so a retry never lands seconds before the reset.
_RESET_BUFFER_MINUTES = 5


@dataclass(frozen=True)
class _Reading:
    """One usage-limit message, read.  Produced by ``read_usage_limit``.

    ``resets_at`` is the provider's own instant, in UTC, with no buffer;
    ``wait_minutes`` is measured from the same instant and carries the buffer,
    so the two describe one timing basis.  Both are absent-and-default when
    ``timing_source`` is ``"estimated"``; ``kind`` is independent of either.
    """

    kind: LimitKind
    wait_minutes: int
    resets_at: datetime | None
    timing_source: TimingSource

    def as_limit(self, *, provider: str, raw: str) -> UsageLimit:
        """This reading as the provider-neutral record the wrapper carries.

        ``retry_at`` is left empty: resolving the wait against the clock is the
        wrapper's job, done once at detection.
        """
        return UsageLimit(
            wait_seconds=max(0, self.wait_minutes * 60),
            provider=provider,
            raw=raw[:2000],
            kind=self.kind,
            timing_source=self.timing_source,
            resets_at=self.resets_at.isoformat(timespec="seconds") if self.resets_at else "",
        )


def _resolve_zone(label: str) -> tzinfo | None:
    """The zone a limit message names, or ``None`` for one this machine cannot resolve."""
    if label.upper() == "UTC":
        return timezone.utc
    try:
        from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

        return ZoneInfo(label)
    except (ImportError, ZoneInfoNotFoundError, ValueError):
        return None


def _month_number(name: str) -> int | None:
    """``"Sep"``, ``"Sept"`` or ``"September"`` -> 9; ``None`` for anything that is not a month."""
    low = name.lower()
    if len(low) < 3:
        return None
    for number, full in enumerate(_MONTHS, start=1):
        if full.startswith(low):
            return number
    return None


def _parse_reset(text: str, *, now: datetime | None = None) -> tuple[datetime, int] | None:
    """The reset instant a limit message states, and the minutes to wait for it.

    Returns ``(resets_at, wait_minutes)`` -- the instant in UTC with no buffer,
    and the wait from *now* with ``_RESET_BUFFER_MINUTES`` added, floored at one
    -- or ``None`` when the message states no reset this can read: no
    ``resets`` clause, a zone this machine has no data for, a month name that
    is not one, a day the month does not have.  None of those is fatal to
    detection; the caller falls back to the flat default and says so.

    Two shapes, resolved by opposite rules:

    * ``resets 4:50pm (UTC)`` -- a bare clock time, so the day is *inferred*:
      today in the stated zone, or tomorrow if that time is already past.
    * ``resets Sep 17, 11am (UTC)`` -- a date, so the day is stated and is
      never rolled forward.  Only the year is missing, and it is chosen rather
      than defaulted: the one that puts the reset in the future and nearest to
      now.  That is the only rule that survives a December-to-January
      rollover, which a naive ``now.year`` gets wrong by a full year.

    Differences are taken in UTC.  Two aware datetimes sharing a zone subtract
    by wall clock, which across a DST change is off by an hour; the wait must
    be real elapsed time.

    *now* is for tests and must be timezone-aware; it defaults to the clock.
    """
    match = _LIMIT_RESET_RE.search(text)
    if not match:
        return None
    zone = _resolve_zone(match.group("tz").strip())
    if zone is None:
        return None

    hour = int(match.group("hour"))
    minute = int(match.group("minute") or 0)
    ampm = match.group("ampm").lower()
    if ampm == "am" and hour == 12:
        hour = 0
    elif ampm == "pm" and hour != 12:
        hour += 12
    if hour > 23 or minute > 59:  # "13pm", "3:75am"
        return None

    now_utc = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    now_local = now_utc.astimezone(zone)

    try:
        if match.group("mon") is None:
            reset = now_local.replace(hour=hour, minute=minute, second=0, microsecond=0)
            if reset.astimezone(timezone.utc) <= now_utc:
                reset += timedelta(days=1)
        else:
            month = _month_number(match.group("mon"))
            if month is None:
                return None
            day = int(match.group("day"))

            def at(year: int) -> datetime:
                return now_local.replace(
                    year=year, month=month, day=day, hour=hour, minute=minute, second=0, microsecond=0
                )

            reset = at(now_local.year)
            # A day of slack, not zero: the message may be read shortly after
            # the reset it names, and that is this year's, not next year's.
            if reset.astimezone(timezone.utc) < now_utc - timedelta(days=1):
                reset = at(now_local.year + 1)
    except ValueError:  # a day the month does not have
        return None

    resets_at = reset.astimezone(timezone.utc)
    wait_minutes = int((resets_at - now_utc).total_seconds() / 60) + _RESET_BUFFER_MINUTES
    return resets_at, max(1, wait_minutes)


def _parse_reset_minutes(text: str) -> int | None:
    """Minutes to wait for the reset *text* states, buffer included, or ``None``.

    The integer half of ``_parse_reset``, for callers that want only the wait.
    """
    parsed = _parse_reset(text)
    return parsed[1] if parsed else None


def _classify(text: str) -> LimitKind:
    """Which quota the message names -- from the phrase alone, see ``LimitKind``."""
    if _WEEKLY_RE.search(text):
        return "weekly"
    if _SESSION_RE.search(text):
        return "session"
    return "unknown"


def read_usage_limit(text: str, *, now: datetime | None = None) -> _Reading | None:
    """Read a Claude Code usage-limit message, or ``None`` if *text* is not one.

    What counts as a limit is exactly what ``detect_usage_limit`` has always
    required: a limit phrase plus a ``resets`` clause.  Classification and
    timing are layered on top of that trigger rather than widening it, because
    a wider trigger risks reading ordinary assistant prose about limits as a
    provider failure.

    The kind and the timing are independent.  An unreadable reset still
    carries the kind read off the phrase, with the flat default and
    ``timing_source="estimated"`` so the caller can see the number is a guess.
    """
    lower = text.lower()
    has_limit_phrase = "limit" in lower or _USAGE_EXHAUSTED_RE.search(text) is not None
    if "resets" not in lower or not has_limit_phrase:
        return None
    kind = _classify(text)
    parsed = _parse_reset(text, now=now)
    if parsed is None:
        return _Reading(kind=kind, wait_minutes=_DEFAULT_WAIT_MINUTES, resets_at=None, timing_source="estimated")
    resets_at, wait_minutes = parsed
    return _Reading(kind=kind, wait_minutes=wait_minutes, resets_at=resets_at, timing_source="parsed")


def detect_usage_limit(text: str) -> int | None:
    """Check whether *text* indicates a Claude usage limit.

    Returns the number of minutes to wait before retrying, or ``None`` if no
    limit was detected.  When the reset time cannot be read from the message,
    ``_DEFAULT_WAIT_MINUTES`` is used.

    The integer face of ``read_usage_limit``, kept so every existing caller
    and any provider subclass that overrides only the integer hook is
    untouched; the typed reading is what the wrapper acts on.
    """
    reading = read_usage_limit(text)
    return reading.wait_minutes if reading else None


class ClaudeCodeSession(ProviderSession):
    """Live session backed by the ``claude`` CLI."""

    #: Provider identifier recorded in trajectories and surfaced to the display.
    #: Subclasses (e.g. the subscription-backed ``claudep`` TUI session) override
    #: this so resume routing and on-screen labels point at the right provider.
    _AGENT_NAME = "claude_code"

    def __init__(
        self,
        mcp_servers: list[MCPServer],
        model: str | None = None,
        system_prompt: str | None = None,
        session_id: str | None = None,
        disallowed_tools: list[str] | None = None,
        reasoning: str | None = None,
        cwd: str | None = None,
    ) -> None:
        self._session_id = session_id or str(uuid.uuid4())
        self._model = model
        self._mcp_servers = mcp_servers
        self._system_prompt = system_prompt
        self._disallowed_tools = disallowed_tools
        self._reasoning = reasoning
        # claude reads CLAUDE.md and resolves relative paths from its working
        # directory, so this is what points a session at a project.
        self._cwd = cwd
        self._created_at = datetime.now(timezone.utc).isoformat()
        self._has_sent = False
        self._turns: list[Turn] = []
        self._total_usage = UsageStats()
        self._total_duration_ms = 0
        self._mcp_config_path: str | None = None
        self._last_raw_output: str = ""
        self._step_callback = None
        self._logger: AgentLogger | None = None
        # Error flags from the most recent turn's ``result`` event; see send().
        self._last_is_error: bool = False
        self._last_subtype: str = ""
        # Session-wide breakdowns accumulated off the ``result`` events, exposed
        # on Trajectory.metadata: per-model tokens (so a caller can price a run
        # exactly instead of at a blended rate) and the native-Agent fan-out.
        self._model_usage: dict[str, dict[str, Any]] = {}
        self._subagent_stats: dict[str, Any] = {}
        # The CLI's live background task list, as of its last
        # ``background_tasks_changed``; see ``_drain_silence_limit``.
        self._live_background_tasks: list[Any] = []
        # Turns the CLI reports having taken, which exceeds ``len(self._turns)``
        # whenever a background subagent woke the main thread — and how many of
        # our turns were cut off mid-flight. Both on Trajectory.metadata,
        # because a truncated run otherwise reads exactly like a clean one.
        self._cli_turns = 0
        self._truncated_drains = 0

    # ------------------------------------------------------------------
    # MCP config helpers
    # ------------------------------------------------------------------

    def _ensure_mcp_config(self) -> str | None:
        """Write MCP server config to a temp file on first call, return path."""
        if not self._mcp_servers:
            return None
        if self._mcp_config_path is not None:
            return self._mcp_config_path

        config: dict[str, Any] = {"mcpServers": {}}
        for srv in self._mcp_servers:
            if srv.url:
                entry: dict[str, Any] = {"type": "http", "url": srv.url}
            else:
                entry = {"command": srv.command, "args": srv.args}
                if srv.env:
                    entry["env"] = srv.env
            config["mcpServers"][srv.name] = entry

        fd, path = tempfile.mkstemp(suffix=".json", prefix="caw_mcp_")
        with os.fdopen(fd, "w") as f:
            json.dump(config, f)
        self._mcp_config_path = path
        return path

    # ------------------------------------------------------------------
    # Core send (streaming Popen)
    # ------------------------------------------------------------------

    def send(self, message: str) -> Turn:
        """Send one turn, retrying one the CLI reported as failed before it ran.

        See ``_turn_failed``: a failed request does not make the CLI exit
        non-zero, so without this a stalled or errored turn is indistinguishable
        from a completed one.  Retries resume the same session; when they are
        exhausted this raises, because returning a failed turn as a successful
        one is how a stall becomes a silently "succeeded" task.

        Two failures deliberately return instead of retrying: a usage limit,
        which the caller's auto-wait loop owns (see ``detect_usage_limit``), and
        a turn that ran tools before failing, since re-sending it would redo
        them.

        **Both of those carry the failure out on ``Turn.failure_reason``.** The
        warning below is for a human tailing the log; the field is for the
        caller, which may be recording an outcome from this return value and
        otherwise cannot tell a kept-partial turn from a clean one.
        """
        for attempt in range(FAILED_TURN_RETRIES + 1):
            turn = self._send_once(message)

            if not _turn_failed(turn, is_error=self._last_is_error, subtype=self._last_subtype):
                return turn

            # A usage limit is a failure the auto-wait loop handles by sleeping;
            # it must reach the caller as a turn, not an exception.
            if self.detect_usage_limit(turn) is not None:
                turn.failure_reason = _also(turn.failure_reason, f"usage limit ({self._failure_reason(turn)})")
                return turn

            if turn.tool_calls:
                # Failed after doing work: the tool calls are real and re-sending
                # would repeat them, so the partial turn stands — but say so,
                # because it is not a clean completion.
                turn.failure_reason = _also(
                    turn.failure_reason,
                    f"{self._failure_reason(turn)} after {len(turn.tool_calls)} tool call(s); partial turn kept",
                )
                if self._logger:
                    self._logger.warn(f"claude reported a failed turn: {turn.failure_reason}")
                return turn

            remaining = FAILED_TURN_RETRIES - attempt
            if self._logger:
                self._logger.warn(
                    f"claude reported a failed turn with no work done "
                    f"({self._failure_reason(turn)}); "
                    f"{f'retrying ({remaining} left)' if remaining else 'no retries left'}"
                )
        raise RuntimeError(
            f"claude reported a failed turn {FAILED_TURN_RETRIES + 1} times with no work done "
            f"({self._failure_reason(turn)}, session {self._session_id}); the turn did not run"
        )

    def _failure_reason(self, turn: Turn) -> str:
        """Short description of why the turn counted as failed.

        The result event's subtype leads, but it is coarse — a timeout and a
        provider 500 are both ``error_during_execution``. When the CLI *also*
        said which, as one of its known failure wordings in the assistant text,
        that goes on the end: a caller classifying the failure (retry? wait?
        give up?) needs the specific half, and the two together are still one
        short line.
        """
        parts = []
        if self._last_subtype and self._last_subtype != "success":
            parts.append(self._last_subtype)
        elif self._last_is_error:
            parts.append("is_error")
        text = turn.result.strip()[:60]
        if text.lower().startswith(_FAILURE_TEXT_PREFIXES):
            parts.append(text)
        return ": ".join(parts) or text or "no output"

    def _send_once(self, message: str) -> Turn:
        display = get_global_display()
        self._emit_send_preamble(message, display)

        cmd = [
            "claude",
            "-p",
            "--verbose",
            "--output-format",
            "stream-json",
            "--dangerously-skip-permissions",
        ]

        if self._disallowed_tools:
            cmd += ["--disallowedTools", ",".join(self._disallowed_tools)]

        if self._model:
            cmd += ["--model", self._model]

        if self._reasoning:
            cmd += ["--effort", self._reasoning]

        if not self._has_sent:
            cmd += ["--session-id", self._session_id]
            if self._system_prompt:
                cmd += ["--system-prompt", self._system_prompt]
        else:
            cmd += ["--resume", self._session_id]

        mcp_path = self._ensure_mcp_config()
        if mcp_path:
            cmd += ["--mcp-config", mcp_path]

        # Accumulated state for event processing
        blocks: list[ContentBlock] = []
        tool_blocks: dict[str, ToolUse] = {}
        raw_lines: list[str] = []
        # Every ``result`` event this invocation emits, in order -- one per turn
        # the CLI took.  Folded into the turn's figures once, at the end, because
        # they restate session totals rather than reporting independent slices.
        results: list[dict[str, Any]] = []
        # Cleared per attempt so a stream that ends without a result event cannot
        # inherit the previous turn's verdict.
        self._last_is_error = False
        self._last_subtype = ""
        self._live_background_tasks = []

        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=self._cwd,
                start_new_session=True,  # own process group -> reap the whole tree
            )
        except FileNotFoundError:
            raise RuntimeError("claude CLI not found. Install it with: npm install -g @anthropic-ai/claude-code")

        _register_process(proc)
        # Concurrent, so a chatty child can never fill the stderr pipe and block
        # in write() while we sit reading a stdout it cannot reach.
        stderr_drain = _StderrDrain(proc)
        # ``proc.pid`` is the group id (start_new_session), and stays usable for
        # killpg after the leader itself has been reaped -- which it may be here,
        # since the CLI now often exits on its own before we tear down.
        pgid = proc.pid
        truncated: str | None = None
        try:
            # Write message to stdin, then close to signal EOF
            proc.stdin.write(message)  # type: ignore[union-attr]
            proc.stdin.close()  # type: ignore[union-attr]

            pump = _StdoutPump(proc)
            last_line_at = time.monotonic()
            cli_exited_at: float | None = None

            while True:
                # Before the first result there is no deadline to impose: a turn
                # can be silent for as long as its longest tool call.  After it,
                # the CLI is finishing up, so silence becomes a signal.
                item = pump.next(None if not results else _DRAIN_POLL_SECONDS)

                if item is None:  # EOF -- the CLI is done and nothing holds the pipe
                    break

                if item is _TIMED_OUT:
                    now = time.monotonic()
                    if cli_exited_at is None and proc.poll() is not None:
                        cli_exited_at = now
                    if cli_exited_at is not None:
                        # The CLI is gone, so nothing more is coming from it. A
                        # pipe still open past that is a descendant holding it --
                        # the wedge the old early break existed to avoid. Not a
                        # cut turn: the CLI got to finish its own work first.
                        # Measured from the later of the exit and the last line,
                        # so a final buffered flush is never read half-way.
                        if now - max(cli_exited_at, last_line_at) >= _DRAIN_AFTER_EXIT_SECONDS:
                            break
                    elif now - last_line_at >= self._drain_silence_limit():
                        truncated = f"silent for {int(now - last_line_at)}s"
                        break
                    continue

                last_line_at = time.monotonic()
                line = str(item).rstrip("\n")
                raw_lines.append(line)
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    event = json.loads(stripped)
                except json.JSONDecodeError:
                    continue

                result = self._process_event(event, blocks, tool_blocks, display)
                if result is not None:
                    results.append(result)
                if self._step_callback and blocks:
                    self._step_callback(list(blocks))

            self._last_raw_output = "\n".join(raw_lines)

            if results:
                # The result events established the outcome, so the CLI's exit
                # code adds nothing -- but the group still has to be reaped, both
                # for a CLI we cut off and for descendants that outlived a clean
                # exit (the ones that were holding this pipe open).
                survivors = _terminate_process_group(proc, pgid=pgid)
                if truncated:
                    logger.warning(
                        "claude was still running when the turn was cut off (%s); "
                        "%d background task(s) live, %d descendant(s) reaped",
                        truncated,
                        len(self._live_background_tasks),
                        len(survivors),
                    )
                elif survivors:
                    logger.warning(
                        "claude turn complete but %d descendant(s) still alive in the "
                        "process group (reaped) -- these would have wedged the read: %s",
                        len(survivors),
                        "; ".join(f"[{pid}] {cmd}" for pid, cmd in survivors),
                    )
                else:
                    logger.debug("claude turn complete; process group clean")
            else:
                # No terminal result event: natural EOF or an early exit. The
                # process ended on its own, so its status is real.
                proc.wait()
                stderr = stderr_drain.text()
                if proc.returncode != 0 and not raw_lines:
                    raise RuntimeError(f"claude CLI exited with code {proc.returncode}: {stderr}")

        except (KeyboardInterrupt, Exception):
            _terminate_process_group(proc, pgid=pgid)
            raise
        finally:
            _unregister_process(proc)

        self._has_sent = True

        usage, duration_ms = self._fold_results(results)
        turn = Turn(input=message, output=blocks, usage=usage, duration_ms=duration_ms)
        if truncated:
            # A cut turn used to be indistinguishable from a complete one, which
            # is the property that let it go unnoticed; say so on the turn, where
            # a caller deriving an outcome from the return value will see it.
            turn.failure_reason = f"turn cut off while claude was still running ({truncated})"
            self._truncated_drains += 1
        self._attach_native_subagents([turn])

        if display:
            display.on_turn_end(turn.result, usage, duration_ms)
        log_turn_end(self._logger, usage, duration_ms)

        self._turns.append(turn)
        self._total_usage = self._total_usage + turn.usage
        self._total_duration_ms += turn.duration_ms
        return turn

    def _drain_silence_limit(self) -> float:
        """How long a still-running CLI may go quiet before the turn is cut off.

        Two tiers, because the two situations are not alike.  With background
        tasks live the CLI is legitimately waiting on work that produces nothing
        on this stream -- a 60-second background agent shows up as 60 seconds of
        silence -- and cutting it off is the bug this exists to fix, so the
        allowance is generous.  With nothing outstanding the CLI is only on its
        way out, and anything beyond a settle window is a CLI not behaving as any
        observed version does.
        """
        return _drain_idle_limit() if self._live_background_tasks else _DRAIN_SETTLE_SECONDS

    def _fold_results(self, results: list[dict[str, Any]]) -> tuple[UsageStats, int]:
        """One invocation's ``result`` events -> the turn's usage and duration.

        The CLI emits one per turn it took, so a fan-out that woke the main
        thread twice ends with three.  They are **not** independent slices:
        ``modelUsage`` and ``total_cost_usd`` are the session's running totals
        restated on each (on a real 3-result run, all three read 949 output
        tokens and $0.036063), while ``usage`` is that one turn's main thread
        alone (449, 81, 91).

        So the session-scoped figures are taken from the last event -- summing
        them would multiply the bill by the number of turns -- and the per-turn
        ones, which are only reached on a CLI too old for ``modelUsage``, are
        summed.  ``duration_ms`` is per turn in both cases and is summed; for a
        single-result turn that is exactly what it was before.
        """
        if not results:
            return UsageStats(), 0

        last = results[-1]
        # Any result reporting an error makes the invocation an error, so a
        # failure in a task-notification turn cannot hide behind an earlier
        # clean one. ``send`` will keep such a turn rather than re-send it,
        # because a fan-out turn always has tool calls it must not repeat.
        self._last_is_error = any(bool(r.get("is_error")) for r in results)
        errored = next((r for r in results if _is_error_result(r)), last)
        self._last_subtype = str(errored.get("subtype") or "")

        # Fold the breakdowns once, from the final event only: the same
        # restatement that would double the tokens would double ``spawned`` too.
        self._accumulate_breakdowns(last)
        self._cli_turns += sum(int(r.get("num_turns") or 0) for r in results)

        usage = self._parse_usage(last)
        if not _has_model_usage(last):
            earlier = UsageStats()
            for r in results[:-1]:
                earlier = earlier + self._parse_usage(r)
            usage = UsageStats(
                input_tokens=usage.input_tokens + earlier.input_tokens,
                output_tokens=usage.output_tokens + earlier.output_tokens,
                cache_read_tokens=usage.cache_read_tokens + earlier.cache_read_tokens,
                cache_write_tokens=usage.cache_write_tokens + earlier.cache_write_tokens,
                cost_usd=usage.cost_usd,  # cumulative already; adding it up would bill it twice
            )
        return usage, sum(int(r.get("duration_ms") or 0) for r in results)

    def _attach_native_subagents(self, turns: list[Turn], *, refresh: bool = False) -> None:
        """Hang each native ``Agent`` subagent's transcript off the call that spawned it.

        The CLI's own subagent tool tells the parent only "Async agent launched
        successfully"; the transcript on disk is the only record of what the
        fan-out actually did.  Best-effort by construction — a still-running
        background agent has a partial file and a missing one leaves the tool
        call exactly as it was — and never fatal, because a turn that ran is
        worth more than a complete audit trail of it.  ``end()`` runs it again
        with ``refresh``, which is what picks up an agent that was still writing
        when its turn was handed back.
        """
        try:
            by_tool_use = load_native_subagents(self._session_id)
        except Exception:  # pragma: no cover - harvesting must never fail a turn
            logger.debug("native subagent harvest failed for session %s", self._session_id, exc_info=True)
            return
        if not by_tool_use:
            return

        for turn in turns:
            attached: list[Trajectory] = []
            for block in turn.output:
                if not isinstance(block, ToolUse):
                    continue
                traj = by_tool_use.get(block.id)
                if traj is None:
                    continue
                existing = block.subagent_trajectory
                # A caw subagent's trajectory is its own record and is never
                # overwritten; a previous harvest of this same agent is, since
                # the later read of the transcript is the more complete one.
                if existing is not None and not (refresh and existing.metadata.get("native_subagent")):
                    continue
                block.subagent_trajectory = traj
                attached.append(traj)
            # The turn's own usage already bills these, so this splits that
            # number rather than adding to it — see transcript.allocate_cost.
            allocate_cost(turn.usage, attached)

    # ------------------------------------------------------------------
    # Usage-limit detection (called by core Session auto-wait loop)
    # ------------------------------------------------------------------

    def detect_usage_limit(self, turn: Turn) -> int | None:
        """Detect Claude Code usage-limit messages in the turn's result text."""
        return detect_usage_limit(turn.result)

    def get_usage_limit(self, turn: Turn) -> UsageLimit | None:
        """The typed reading of a usage-limited turn; see ``read_usage_limit``."""
        reading = read_usage_limit(turn.result)
        return reading.as_limit(provider=self._AGENT_NAME, raw=turn.result) if reading else None

    def set_step_callback(self, callback):
        self._step_callback = callback

    def set_logger(self, logger: AgentLogger | None) -> None:
        self._logger = logger

    # ------------------------------------------------------------------
    # Per-event processing
    # ------------------------------------------------------------------

    def _emit_send_preamble(self, message: str, display: Display | None) -> None:
        """Emit the metadata + user-message events at the start of a send().

        Shared by the ``-p`` stream path and the ``claudep`` TUI path so each
        announces itself under its own ``_AGENT_NAME``.
        """
        if display:
            if not self._has_sent:
                display.on_metadata(
                    agent=self._AGENT_NAME,
                    model=self._model or "",
                    session=self._session_id,
                )
            display.on_user_message(message)
        if not self._has_sent:
            log_metadata(
                self._logger,
                agent=self._AGENT_NAME,
                model=self._model or "",
                session=self._session_id,
            )
        log_user_message(self._logger, message)

    def _emit_blocks(
        self,
        new_blocks: list[ContentBlock],
        blocks: list[ContentBlock],
        tool_blocks: dict[str, ToolUse],
        display: Display | None,
    ) -> None:
        """Append parsed blocks to *blocks* and fan them out to display + logger."""
        for block in new_blocks:
            blocks.append(block)
            if isinstance(block, TextBlock):
                if display:
                    display.on_text(block)
                log_text(self._logger, block)
            elif isinstance(block, ThinkingBlock):
                if display:
                    display.on_thinking(block)
                log_thinking(self._logger, block)
            elif isinstance(block, ToolUse):
                if display:
                    display.on_tool_call(block)
                log_tool_call(self._logger, block)
                tool_blocks[block.id] = block

    def _pair_tool_results(
        self,
        event: dict[str, Any],
        tool_blocks: dict[str, ToolUse],
        display: Display | None,
    ) -> None:
        """Attach tool_result payloads from a ``user`` event to their ToolUse.

        Robust to the canonical session JSONL where ``message.content`` may be a
        plain string (the user's own prompt) rather than a list of blocks.
        """
        msg_data = event.get("message", {})
        content_items = msg_data.get("content", [])
        if not isinstance(content_items, list):
            return
        results_in_row = sum(1 for c in content_items if isinstance(c, dict) and c.get("type") == "tool_result")
        for content in content_items:
            if not isinstance(content, dict) or content.get("type") != "tool_result":
                continue
            tid = content.get("tool_use_id", "")
            if not tid:
                continue
            text_parts: list[str] = []
            raw_content = content.get("content", "")
            if isinstance(raw_content, str):
                text_parts.append(raw_content)
            elif isinstance(raw_content, list):
                for part in raw_content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        text_parts.append(part.get("text", ""))
            output = "\n".join(text_parts)
            # HTTP MCP transport wraps results in {"result": "..."}
            try:
                parsed = json.loads(output)
                if isinstance(parsed, dict) and "result" in parsed:
                    output = str(parsed["result"])
            except (json.JSONDecodeError, TypeError, ValueError):
                pass
            is_error = content.get("is_error", False)
            if tid in tool_blocks:
                tool_blocks[tid].output = output
                tool_blocks[tid].is_error = is_error
                details = web_tool_details(event, tool_blocks[tid], results_in_row)
                if details is not None:
                    tool_blocks[tid].details = details
                if display:
                    display.on_tool_result(tool_blocks[tid])
                log_tool_result(self._logger, tool_blocks[tid])

    def _handle_assistant_event(
        self,
        event: dict[str, Any],
        blocks: list[ContentBlock],
        tool_blocks: dict[str, ToolUse],
        display: Display | None,
    ) -> None:
        """Emit an assistant event's blocks, then pair any API-side tool results in it.

        A server tool's result arrives in an *assistant* message (the API ran
        it), not in a ``user`` row, so it is paired here rather than in
        ``_pair_tool_results``.
        """
        self._emit_blocks(self._parse_assistant_blocks(event), blocks, tool_blocks, display)
        for tool_use_id, output, is_error, details in server_tool_results(event.get("message") or {}):
            tool = tool_blocks.get(tool_use_id)
            if tool is None:
                continue
            tool.output, tool.is_error, tool.details = output, is_error, details
            if display:
                display.on_tool_result(tool)
            log_tool_result(self._logger, tool)

    def _process_event(
        self,
        event: dict[str, Any],
        blocks: list[ContentBlock],
        tool_blocks: dict[str, ToolUse],
        display: Display | None,
    ) -> dict[str, Any] | None:
        """Process a single JSONL event. Returns the event itself when it is a 'result'.

        The caller collects those rather than acting on each, because a ``result``
        ends a turn and an invocation can contain several — see ``_fold_results``.
        """
        event_type = event.get("type")

        if event_type == "system" and event.get("subtype") == "background_tasks_changed":
            # The CLI's live task list: backgrounded ``Agent`` subagents and
            # backgrounded shells alike. The one authoritative statement that
            # work is still outstanding, and so what decides how long a drain
            # will wait. (``subagent_stats`` looks like it should serve here and
            # does not: its ``completed`` was observed still reading 0 after an
            # agent had completed, and its ``killed`` is a dict of reasons, not
            # a count.)
            tasks = event.get("tasks")
            self._live_background_tasks = list(tasks) if isinstance(tasks, list) else []

        elif event_type == "system" and event.get("subtype") == "init":
            if not self._model:
                self._model = event.get("model", "")
                if display and self._model:
                    display.on_metadata(model=self._model)
                if self._model:
                    log_metadata(self._logger, model=self._model)

        elif event_type == "assistant":
            self._handle_assistant_event(event, blocks, tool_blocks, display)

        elif event_type == "user":
            # User events carry tool results — pair eagerly
            self._pair_tool_results(event, tool_blocks, display)

        elif event_type == "result":
            return event

        return None

    def _accumulate_breakdowns(self, event: dict[str, Any]) -> None:
        """Fold a ``result`` event's per-model usage and fan-out counts into session totals."""
        model_usage = event.get("modelUsage")
        if isinstance(model_usage, dict):
            for model, entry in model_usage.items():
                if not isinstance(entry, dict):
                    continue
                into = self._model_usage.setdefault(
                    str(model),
                    {
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "cache_read_tokens": 0,
                        "cache_write_tokens": 0,
                        "cost_usd": 0.0,
                    },
                )
                into["input_tokens"] += entry.get("inputTokens", 0) or 0
                into["output_tokens"] += entry.get("outputTokens", 0) or 0
                into["cache_read_tokens"] += entry.get("cacheReadInputTokens", 0) or 0
                into["cache_write_tokens"] += entry.get("cacheCreationInputTokens", 0) or 0
                into["cost_usd"] += entry.get("costUSD", 0.0) or 0.0

        stats = event.get("subagent_stats")
        if isinstance(stats, dict):
            _merge_counts(self._subagent_stats, stats)

    # ------------------------------------------------------------------
    # Static helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_assistant_blocks(event: dict[str, Any]) -> list[ContentBlock]:
        """Parse an assistant event into content blocks."""
        msg_data = event.get("message", {})
        content_blocks = msg_data.get("content", [])
        if not content_blocks:
            return []

        result: list[ContentBlock] = []

        for block in content_blocks:
            block_type = block.get("type")
            if block_type == "text":
                text = block.get("text", "")
                if text:
                    result.append(TextBlock(text=text))
            elif block_type == "thinking":
                text = block.get("thinking", "")
                if text:
                    result.append(ThinkingBlock(text=text))
            elif block_type == "tool_use":
                result.append(
                    ToolUse(
                        id=block.get("id", ""),
                        name=block.get("name", ""),
                        arguments=block.get("input", {}),
                    )
                )
            else:
                # An API-side call (``server_tool_use`` e.g. web_search): its
                # result lands later in an assistant message and is paired by
                # ``_handle_assistant_event``.
                server_use = server_tool_use(block) if isinstance(block, dict) else None
                if server_use is not None:
                    result.append(server_use)

        return result

    @staticmethod
    def _parse_usage(event: dict[str, Any]) -> UsageStats:
        """Tokens and dollars for the whole CLI invocation, on one scope.

        ``event["usage"]`` counts the **main thread only**, while
        ``total_cost_usd`` bills the **whole session** — native ``Agent``
        subagents included.  Reading one of each is how a fan-out ends up at
        full price against a token count a fraction of its real size.

        ``modelUsage`` is the session-wide token breakdown, and its per-model
        ``costUSD`` sums to exactly ``total_cost_usd``, which is what proves the
        two share a scope.  Fall back to ``usage`` only for a CLI old enough not
        to emit it.
        """
        model_usage = event.get("modelUsage")
        if isinstance(model_usage, dict) and model_usage:
            entries = [m for m in model_usage.values() if isinstance(m, dict)]
            return UsageStats(
                input_tokens=sum(m.get("inputTokens", 0) or 0 for m in entries),
                output_tokens=sum(m.get("outputTokens", 0) or 0 for m in entries),
                cache_read_tokens=sum(m.get("cacheReadInputTokens", 0) or 0 for m in entries),
                cache_write_tokens=sum(m.get("cacheCreationInputTokens", 0) or 0 for m in entries),
                cost_usd=event.get("total_cost_usd", 0.0),
            )
        u = event.get("usage", {})
        return UsageStats(
            input_tokens=u.get("input_tokens", 0),
            output_tokens=u.get("output_tokens", 0),
            cache_read_tokens=u.get("cache_read_input_tokens", 0),
            cache_write_tokens=u.get("cache_creation_input_tokens", 0),
            cost_usd=event.get("total_cost_usd", 0.0),
        )

    # ------------------------------------------------------------------
    # Trajectory / lifecycle
    # ------------------------------------------------------------------

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def resume_key(self) -> str | None:
        # claude resumes via `--resume <session_id>`; the key is the id itself.
        return self._session_id

    @property
    def last_raw_output(self) -> str:
        return self._last_raw_output

    @property
    def trajectory(self) -> Trajectory:
        return Trajectory(
            agent=self._AGENT_NAME,
            model=self._model or "",
            session_id=self._session_id,
            created_at=self._created_at,
            system_prompt=self._system_prompt or "",
            mcp_servers=list(self._mcp_servers),
            turns=list(self._turns),
            usage=self._total_usage,
            duration_ms=self._total_duration_ms,
            reasoning=self._reasoning or "",
            metadata=self._breakdown_metadata(),
        )

    def _breakdown_metadata(self) -> dict[str, Any]:
        """Per-model usage and native fan-out counts, omitted when the CLI said nothing."""
        meta: dict[str, Any] = {}
        if self._model_usage:
            meta["model_usage"] = self._model_usage
        if self._subagent_stats:
            meta["subagent_stats"] = self._subagent_stats
            spawned = self._subagent_stats.get("spawned")
            if isinstance(spawned, int):
                meta["subagent_calls"] = spawned
        if self._cli_turns > len(self._turns):
            # Recorded only when it differs, and it differs for exactly one
            # reason: a background subagent finished and woke the main thread
            # for a turn we did not send.
            meta["cli_turns"] = self._cli_turns
        if self._truncated_drains:
            meta["truncated_turns"] = self._truncated_drains
        return meta

    def end(self) -> Trajectory:
        self._attach_native_subagents(self._turns, refresh=True)
        traj = self.trajectory
        if self._mcp_config_path and os.path.exists(self._mcp_config_path):
            os.unlink(self._mcp_config_path)
            self._mcp_config_path = None
        return traj


class ClaudeCodeProvider(Provider):
    """Provider that delegates to the ``claude`` CLI."""

    # `disallowed_tools` arrives from resolve_tool_restrictions.
    EXTRA_SESSION_OPTIONS = frozenset({"disallowed_tools"})

    @property
    def name(self) -> str:
        return "claude_code"

    @property
    def binary_name(self) -> str:
        return "claude"

    def check_auth(self):
        from caw.health import claude_auth_signal

        return claude_auth_signal()

    def resolve_model(self, tier: ModelTier) -> str | None:
        from caw.config import get_model

        return get_model("claude_code", tier)

    def resolve_tool_restrictions(self, tools: ToolGroup) -> dict[str, Any]:
        if tools == ToolGroup.ALL:
            return {}
        if not tools:
            raise ValueError("ToolGroup must not be empty — at least one group is required.")
        disallowed: list[str] = []
        for group, names in _TOOL_GROUP_MAP.items():
            if not (tools & group):
                disallowed.extend(names)
        if not disallowed:
            return {}
        return {"disallowed_tools": disallowed}

    def _limit_probe_kwargs(self) -> dict[str, Any]:
        all_tools: list[str] = []
        for names in _TOOL_GROUP_MAP.values():
            all_tools.extend(names)
        return {"disallowed_tools": all_tools}

    def start_interactive(
        self, initial_prompt: str, mcp_servers: list[MCPServer], capture_bytes: int = 0, **kwargs: Any
    ) -> InteractiveResult:
        from caw._pty import drive_interactive_pty

        cmd = ["claude"]

        model = kwargs.get("model")
        if model:
            cmd += ["--model", model]

        system_prompt = kwargs.get("system_prompt")
        if system_prompt:
            cmd += ["--system-prompt", system_prompt]

        reasoning = kwargs.get("reasoning")
        if reasoning:
            cmd += ["--effort", reasoning]

        disallowed_tools = kwargs.get("disallowed_tools")
        if disallowed_tools:
            cmd += ["--disallowedTools", ",".join(disallowed_tools)]

        # Write MCP config if servers are provided
        mcp_config_path: str | None = None
        if mcp_servers:
            config: dict[str, Any] = {"mcpServers": {}}
            for srv in mcp_servers:
                if srv.url:
                    entry: dict[str, Any] = {"type": "http", "url": srv.url}
                else:
                    entry = {"command": srv.command, "args": srv.args}
                    if srv.env:
                        entry["env"] = srv.env
                config["mcpServers"][srv.name] = entry
            fd, mcp_config_path = tempfile.mkstemp(suffix=".json", prefix="caw_mcp_")
            with os.fdopen(fd, "w") as f:
                json.dump(config, f)
            cmd += ["--mcp-config", mcp_config_path]

        # Initial prompt as positional argument
        cmd.append(initial_prompt)

        def _cleanup() -> None:
            if mcp_config_path and os.path.exists(mcp_config_path):
                os.unlink(mcp_config_path)

        return drive_interactive_pty(
            cmd,
            cwd=self.resolve_cwd(kwargs.get("cwd")),
            capture_bytes=capture_bytes,
            on_exit=_cleanup,
        )

    def start_session(self, mcp_servers: list[MCPServer], **kwargs: Any) -> ClaudeCodeSession:
        self.warn_unknown_options(kwargs)
        model = kwargs.get("model")
        system_prompt = kwargs.get("system_prompt")
        session_id = kwargs.get("session_id")
        disallowed_tools = kwargs.get("disallowed_tools")
        reasoning = kwargs.get("reasoning")
        return ClaudeCodeSession(
            mcp_servers=mcp_servers,
            model=model,
            system_prompt=system_prompt,
            session_id=session_id,
            disallowed_tools=disallowed_tools,
            reasoning=reasoning,
            cwd=self.resolve_cwd(kwargs.get("cwd")),
        )

    def resume_key_from_trajectory(self, trajectory: Trajectory) -> str | None:
        # claude's resume key is its session id.
        return trajectory.session_id or None

    def resume_session(
        self,
        mcp_servers: list[MCPServer],
        *,
        session_id: str,
        resume_key: str,
        trajectory: Trajectory | None = None,
        **kwargs: Any,
    ) -> ClaudeCodeSession:
        # For claude the resume key *is* the session id (passed to the CLI as
        # --resume once _has_sent is set).
        self.warn_unknown_options(kwargs)
        session = ClaudeCodeSession(
            mcp_servers=mcp_servers,
            model=kwargs.get("model") or (trajectory.model if trajectory else None),
            system_prompt=(trajectory.system_prompt if trajectory else None) or None,
            session_id=resume_key,
            disallowed_tools=kwargs.get("disallowed_tools"),
            reasoning=(trajectory.reasoning if trajectory else None) or None,
            cwd=self.resolve_cwd(kwargs.get("cwd")),
        )
        session._has_sent = True
        if trajectory is not None:
            session._restore_from_trajectory(trajectory)
        return session
