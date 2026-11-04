"""Codex provider — wraps the ``codex`` CLI in JSON mode."""

from __future__ import annotations

import atexit
import json
import logging
import os
import re
import subprocess
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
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
    MCPServer,
    ModelTier,
    TextBlock,
    ThinkingBlock,
    ToolGroup,
    ToolUse,
    Trajectory,
    Turn,
    UsageLimit,
    UsageStats,
)
from caw.pricing import compute_cost
from caw.provider import Provider, ProviderSession

# Reuse the process-group teardown shared with the claude_code provider so a
# leftover descendant can't hold our stdout pipe open and wedge the read.
from caw.providers.claude_code import _Reading, _StderrDrain, _terminate_process_group

logger = logging.getLogger(__name__)

# -- Usage-limit detection ----------------------------------------------------

_CODEX_LIMIT_RE = re.compile(
    r"try again at\s+(\d{1,2}):(\d{2})\s*(AM|PM)",
    re.IGNORECASE,
)

_DEFAULT_WAIT_MINUTES = 60

#: Added to every parsed wait so a retry never lands seconds before the reset.
_RESET_BUFFER_MINUTES = 5

# Transient stream-retry notices that codex emits as `error` events while it
# reconnects on its own (e.g. "Reconnecting... 2/5 (stream disconnected before
# completion: ...)"). These must not abort the turn — codex retries internally
# and emits turn.failed only once retries are exhausted.
_TRANSIENT_STREAM_ERROR_RE = re.compile(r"^Reconnecting\.{3}\s+\d+/\d+")


# -- Web search items ---------------------------------------------------------

#: The ``item.type`` values this adapter maps to trajectory blocks. Anything
#: else codex emits is logged once per session rather than dropped silently.
_KNOWN_ITEM_TYPES = frozenset(
    {"command_execution", "mcp_tool_call", "file_change", "reasoning", "agent_message", "web_search"}
)

#: Longest snippet kept per result line in a web search's text output. The
#: structured results (``ToolUse.details``) keep the full snippet.
_WEB_SNIPPET_CHARS = 200

#: What a web search reads as when codex started it and never completed it.
#: codex emits no completion when the search request fails, so an open search
#: at turn end is a failed one as far as the stream can tell.
WEB_SEARCH_INCOMPLETE = "web search did not complete: codex emitted no item.completed for it"


def _one_line(value: Any, limit: int | None = None) -> str:
    text = " ".join(str(value).split())
    if limit is not None and len(text) > limit:
        text = text[: limit - 3] + "..."
    return text


def _web_search_arguments(item: dict[str, Any]) -> dict[str, Any]:
    """A web_search item's call, as tool arguments: the display query plus the action.

    ``action`` is kept whole (``search`` / ``open_page`` / ``find_in_page`` /
    ``other``) because it is the only record of what was searched or opened;
    the top-level ``query`` is codex's display string for it.
    """
    action = item.get("action")
    return {"query": item.get("query") or "", "action": action if isinstance(action, dict) else {}}


def _web_search_output(results: Any) -> str:
    """One line per result: ``ref_id | title | url | snippet``."""
    if results is None:
        return "(codex reported no structured results for this web search)"
    if not isinstance(results, list):
        return _one_line(json.dumps(results), _WEB_SNIPPET_CHARS)
    if not results:
        return "(no results)"
    lines: list[str] = []
    for result in results:
        if not isinstance(result, dict):
            lines.append(_one_line(json.dumps(result), _WEB_SNIPPET_CHARS))
            continue
        lines.append(
            " | ".join(
                [
                    _one_line(result.get("ref_id", "")),
                    _one_line(result.get("title", "")),
                    _one_line(result.get("url", "")),
                    _one_line(result.get("snippet", ""), _WEB_SNIPPET_CHARS),
                ]
            )
        )
    return "\n".join(lines)


def _command_failed(item: dict[str, Any]) -> bool:
    """A command failed if codex says so or it exited non-zero.

    ``exit_code`` is ``None`` for a command codex closed at turn end without
    an exit (it reports those as ``completed``), which is not a failure.
    """
    if item.get("status") in ("failed", "declined"):
        return True
    exit_code = item.get("exit_code")
    return exit_code is not None and exit_code != 0


def _file_change_arguments(item: dict[str, Any]) -> dict[str, Any]:
    """``{"changes": [{"path", "kind"}, ...]}`` — what codex reports about a patch."""
    changes = item.get("changes")
    if not isinstance(changes, list):
        return {"changes": []}
    return {
        "changes": [
            {"path": c.get("path", ""), "kind": c.get("kind", "")}
            if isinstance(c, dict)
            else {"path": str(c), "kind": ""}
            for c in changes
        ]
    }


def _file_change_output(item: dict[str, Any]) -> str:
    """One ``<kind> <path>`` line per changed file, plus the status if not completed."""
    lines = [f"{c['kind'] or '?'} {c['path']}" for c in _file_change_arguments(item)["changes"]]
    status = item.get("status")
    if status and status != "completed":
        lines.append(f"(patch {status})")
    return "\n".join(lines) if lines else "(no files reported)"


def _parse_codex_reset(text: str, *, now: datetime | None = None) -> tuple[datetime, int] | None:
    """The reset a Codex limit message states, and the minutes to wait for it.

    Expected format: ``"try again at 3:47 PM"``.  No zone is given, so the
    clock is read as local time, and the day is inferred: today, or tomorrow
    if that time is already past.  Returns ``(resets_at, wait_minutes)`` --
    the instant in UTC with no buffer, and the wait with
    ``_RESET_BUFFER_MINUTES`` added -- or ``None`` if the pattern is absent.

    *now* is for tests and must be timezone-aware; it defaults to the clock.
    """
    match = _CODEX_LIMIT_RE.search(text)
    if not match:
        return None

    hour = int(match.group(1))
    minute = int(match.group(2))
    ampm = match.group(3).lower()

    # Convert 12-hour to 24-hour
    if ampm == "am" and hour == 12:
        hour = 0
    elif ampm == "pm" and hour != 12:
        hour += 12
    if hour > 23 or minute > 59:
        return None

    now_local = (now or datetime.now(timezone.utc)).astimezone()  # aware, local zone
    reset_time = now_local.replace(hour=hour, minute=minute, second=0, microsecond=0)

    if reset_time <= now_local:
        reset_time += timedelta(days=1)

    resets_at = reset_time.astimezone(timezone.utc)
    wait_minutes = int((resets_at - now_local.astimezone(timezone.utc)).total_seconds() / 60) + _RESET_BUFFER_MINUTES
    return resets_at, max(1, wait_minutes)


def _parse_codex_reset_minutes(text: str) -> int | None:
    """Minutes to wait for the reset *text* states, buffer included, or ``None``."""
    parsed = _parse_codex_reset(text)
    return parsed[1] if parsed else None


def read_codex_usage_limit(text: str, *, now: datetime | None = None) -> _Reading | None:
    """Read a Codex usage-limit message, or ``None`` if *text* is not one.

    ``kind`` is always ``"unknown"``: Codex's wording does not say which quota
    ran out, and a guess would be worse than saying so -- classifying its
    messages is separate work.  The timing is reported honestly too:
    ``"parsed"`` when the clock was read, ``"estimated"`` for the flat default.
    """
    if "usage limit" not in text.lower():
        return None
    parsed = _parse_codex_reset(text, now=now)
    if parsed is None:
        return _Reading(kind="unknown", wait_minutes=_DEFAULT_WAIT_MINUTES, resets_at=None, timing_source="estimated")
    resets_at, wait_minutes = parsed
    return _Reading(kind="unknown", wait_minutes=wait_minutes, resets_at=resets_at, timing_source="parsed")


def detect_codex_usage_limit(text: str) -> int | None:
    """Check whether *text* indicates a Codex usage limit.

    Returns the number of minutes to wait before retrying, or ``None`` if no
    limit was detected.  The integer face of ``read_codex_usage_limit``.
    """
    reading = read_codex_usage_limit(text)
    return reading.wait_minutes if reading else None


# -- Model backfill from codex's rollout log ----------------------------------
#
# `codex exec --json` never names the model it ran: no event in the stream
# carries one.  A session started without an explicit `-m` therefore recorded an
# empty model and priced every turn at $0.  Codex's own rollout log does record
# it, in a `turn_context` event written at the start of each turn, so we read it
# back from there.


def _codex_home() -> Path:
    """Codex's state directory (``$CODEX_HOME``, else ``~/.codex``)."""
    home = os.environ.get("CODEX_HOME")
    return Path(home).expanduser() if home else Path.home() / ".codex"


def _find_rollout(thread_id: str) -> Path | None:
    """Locate the rollout log codex wrote for *thread_id*."""
    root = _codex_home() / "sessions"
    if not thread_id or not root.is_dir():
        return None
    # Rollouts live at sessions/YYYY/MM/DD/rollout-<local timestamp>-<thread
    # id>.jsonl.  Today's directory is the overwhelmingly common case, so try it
    # before walking a tree that accumulates a file per session forever.
    pattern = f"rollout-*-{thread_id}.jsonl"
    matches = sorted((root / datetime.now().strftime("%Y/%m/%d")).glob(pattern))
    if not matches:
        matches = sorted(root.rglob(pattern))
    return matches[-1] if matches else None


def _rollout_model(path: Path) -> str | None:
    """Read the model out of the first ``turn_context`` event in a rollout log."""
    try:
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                # Cheap prefilter: rollout lines are large (the whole system
                # prompt is one of them) and only one type carries a model.
                if '"turn_context"' not in line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get("type") != "turn_context":
                    continue
                model = event.get("payload", {}).get("model")
                if isinstance(model, str) and model:
                    return model
    except OSError:
        logger.debug("Could not read codex rollout at %s", path, exc_info=True)
    return None


# -- Subprocess registry + atexit cleanup -------------------------------------

_active_processes: set[subprocess.Popen] = set()
_process_lock = threading.Lock()


def _register_process(proc: subprocess.Popen) -> None:
    with _process_lock:
        _active_processes.add(proc)


def _unregister_process(proc: subprocess.Popen) -> None:
    with _process_lock:
        _active_processes.discard(proc)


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


# -- MCP config helpers -------------------------------------------------------


def _build_extra_config_args(extra: dict[str, Any]) -> list[str]:
    """Turn ``{"a.b": True}`` into ``-c a.b=true`` flags for the codex CLI.

    codex reads config overrides as TOML values, and ``json.dumps`` already
    emits valid TOML for every scalar and list JSON can express: ``true``, a
    quoted string, a bare number, a bracketed array. Nested tables are
    addressed with dotted keys, the way codex's own ``-c`` expects them, so
    there is nothing here that needs a TOML writer.
    """
    args: list[str] = []
    for key, value in extra.items():
        args += ["-c", f"{key}={json.dumps(value)}"]
    return args


def _build_mcp_config_args(mcp_servers: list[MCPServer]) -> list[str]:
    """Build ``-c`` config-override flags wiring up MCP servers for ``codex``.

    Shared by the headless ``exec`` path and the interactive TUI path.
    """
    args: list[str] = []
    for srv in mcp_servers:
        if srv.url:
            args += ["-c", f'mcp_servers.{srv.name}.url="{srv.url}"']
        else:
            args += ["-c", f'mcp_servers.{srv.name}.command="{srv.command}"']
            if srv.args:
                args += ["-c", f"mcp_servers.{srv.name}.args={json.dumps(srv.args)}"]
    return args


class CodexSession(ProviderSession):
    """Live session backed by the ``codex`` CLI."""

    def __init__(
        self,
        mcp_servers: list[MCPServer],
        model: str | None = None,
        system_prompt: str | None = None,
        session_id: str | None = None,
        reasoning: str | None = None,
        sandbox: str | None = None,
        cwd: str | None = None,
        extra_config: dict[str, Any] | None = None,
    ) -> None:
        self._session_id = session_id or str(uuid.uuid4())
        self._model = model
        self._mcp_servers = mcp_servers
        self._system_prompt = system_prompt
        self._reasoning = reasoning
        self._sandbox = sandbox
        # codex takes its workspace root from the working directory, so this is
        # what confines `--sandbox workspace-write` to a particular tree.
        self._cwd = cwd
        self._extra_config = dict(extra_config or {})
        self._created_at = datetime.now(timezone.utc).isoformat()
        self._has_sent = False
        self._thread_id: str | None = None
        # Model read back from codex's rollout log when the caller pinned none.
        self._detected_model: str = ""
        self._model_lookup_done = False
        self._turns: list[Turn] = []
        self._total_usage = UsageStats()
        self._total_duration_ms = 0
        self._last_raw_output: str = ""
        self._step_callback = None
        self._logger: AgentLogger | None = None
        # Web searches seen on item.started and not yet completed, by item id.
        # Their call is announced on completion, when the arguments are known;
        # whatever is still here at turn end is closed out as incomplete.
        self._open_web_searches: dict[str, ToolUse] = {}
        # Item types already reported as unhandled, so each is logged once.
        self._unhandled_item_types: set[str] = set()

    def set_step_callback(self, callback):
        self._step_callback = callback

    def set_logger(self, logger: AgentLogger | None) -> None:
        self._logger = logger

    # ------------------------------------------------------------------
    # MCP config helpers
    # ------------------------------------------------------------------

    def _mcp_config_args(self) -> list[str]:
        """Build ``-c`` config override flags for MCP servers."""
        return _build_mcp_config_args(self._mcp_servers)

    def _extra_config_args(self) -> list[str]:
        """Build ``-c`` flags for the caller's own config overrides."""
        return _build_extra_config_args(self._extra_config)

    # ------------------------------------------------------------------
    # Core send (streaming Popen)
    # ------------------------------------------------------------------

    def send(self, message: str) -> Turn:
        display = get_global_display()

        if display:
            if not self._has_sent:
                display.on_metadata(
                    agent="codex",
                    model=self._model or "",
                    session=self._session_id,
                )
            display.on_user_message(message)
        if not self._has_sent:
            log_metadata(
                self._logger,
                agent="codex",
                model=self._model or "",
                session=self._session_id,
            )
        log_user_message(self._logger, message)

        # Build the prompt (prepend system prompt on first turn)
        prompt = message
        if not self._has_sent and self._system_prompt:
            prompt = f"{self._system_prompt}\n\n{message}"

        # Build sandbox flags. `--full-auto` used to accompany `--sandbox` here;
        # `codex exec` no longer accepts it and exits 2 with "unexpected
        # argument '--full-auto' found" before doing any work, so every
        # restrictive sandbox was unusable. `--sandbox` alone is the current
        # spelling (the TUI path below already dropped it for the same reason).
        if self._sandbox is None or self._sandbox == "danger-full-access":
            sandbox_flags = ["--dangerously-bypass-approvals-and-sandbox"]
        else:
            sandbox_flags = ["--sandbox", self._sandbox]

        # Build command
        if not self._has_sent:
            cmd = (
                ["codex", "exec"]
                + sandbox_flags
                + [
                    "--skip-git-repo-check",
                    "--json",
                ]
            )
        else:
            cmd = (
                ["codex", "exec", "resume", self._thread_id or ""]
                + sandbox_flags
                + [
                    "--skip-git-repo-check",
                    "--json",
                ]
            )

        if self._model:
            cmd += ["-m", self._model]

        if self._reasoning:
            cmd += ["-c", f'model_reasoning_effort="{self._reasoning}"']

        cmd += self._mcp_config_args()
        cmd += self._extra_config_args()

        # Prompt as positional arg (last)
        cmd.append(prompt)

        # Accumulated state for event processing
        blocks: list[ContentBlock] = []
        tool_blocks: dict[str, ToolUse] = {}
        usage = UsageStats()
        raw_lines: list[str] = []
        self._open_web_searches = {}

        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=self._cwd,
                start_new_session=True,  # own process group -> reap the whole tree
            )
        except FileNotFoundError:
            raise RuntimeError("codex CLI not found. Install it with: npm install -g @openai/codex")

        _register_process(proc)
        # Concurrent, so a chatty child can never fill the stderr pipe and block
        # in write() while we sit reading a stdout it cannot reach.
        stderr_drain = _StderrDrain(proc)
        try:
            # Stream stdout line by line
            saw_result = False
            for line in proc.stdout:  # type: ignore[union-attr]
                line = line.rstrip("\n")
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
                    usage = result
                    saw_result = True
                if self._step_callback and blocks:
                    self._step_callback(list(blocks))
                if saw_result:
                    # Turn complete (terminal 'turn.completed' event). Stop reading
                    # rather than wait for stdout EOF, which a descendant the agent
                    # left running could hold open forever; reap the group below.
                    break

            self._last_raw_output = "\n".join(raw_lines)

            if saw_result:
                # The CLI is killed below, so its exit code is ours and says
                # nothing; turn.completed already established the outcome.
                survivors = _terminate_process_group(proc)
                if survivors:
                    logger.warning(
                        "codex turn complete but %d descendant(s) still alive in the "
                        "process group (reaped) -- these would have wedged the read: %s",
                        len(survivors),
                        "; ".join(f"[{pid}] {cmd}" for pid, cmd in survivors),
                    )
                else:
                    logger.debug("codex turn complete; process group clean")
            else:
                # No terminal event: natural EOF or an early exit. The process
                # ended on its own, so its status is real.
                proc.wait()
                stderr = stderr_drain.text()
                if proc.returncode != 0 and not raw_lines:
                    raise RuntimeError(f"codex CLI exited with code {proc.returncode}: {stderr}")

        except (KeyboardInterrupt, Exception):
            _terminate_process_group(proc)
            raise
        finally:
            _unregister_process(proc)

        self._has_sent = True
        self._close_open_web_searches(display)

        turn = Turn(input=message, output=blocks, usage=usage, duration_ms=0)

        if display:
            display.on_turn_end(turn.result, usage, 0)
        log_turn_end(self._logger, usage, 0)

        self._turns.append(turn)
        self._total_usage = self._total_usage + turn.usage
        return turn

    # ------------------------------------------------------------------
    # Usage-limit detection (called by core Session auto-wait loop)
    # ------------------------------------------------------------------

    def detect_usage_limit(self, turn: Turn) -> int | None:
        """Detect Codex usage-limit messages in the turn's result text."""
        return detect_codex_usage_limit(turn.result)

    def get_usage_limit(self, turn: Turn) -> UsageLimit | None:
        """The typed reading of a usage-limited turn; see ``read_codex_usage_limit``."""
        reading = read_codex_usage_limit(turn.result)
        return reading.as_limit(provider="codex", raw=turn.result) if reading else None

    # ------------------------------------------------------------------
    # Per-event processing
    # ------------------------------------------------------------------

    def _process_event(
        self,
        event: dict[str, Any],
        blocks: list[ContentBlock],
        tool_blocks: dict[str, ToolUse],
        display: Display | None,
    ) -> UsageStats | None:
        """Process a single JSONL event. Returns UsageStats on ``turn.completed``."""
        event_type = event.get("type")

        if event_type == "thread.started":
            self._thread_id = event.get("thread_id")

        elif event_type == "item.started":
            item = event.get("item", {})
            item_type = item.get("type")
            tool_id = item.get("id", str(uuid.uuid4()))

            if item_type == "command_execution":
                block = ToolUse(
                    id=tool_id,
                    name="command_execution",
                    arguments={"command": item.get("command", "")},
                )
                blocks.append(block)
                tool_blocks[tool_id] = block
                if display:
                    display.on_tool_call(block)
                log_tool_call(self._logger, block)

            elif item_type == "mcp_tool_call":
                server = item.get("server", "")
                tool_name = item.get("tool", "")
                arguments = item.get("arguments", {})
                block = ToolUse(
                    id=tool_id,
                    name=f"{server}.{tool_name}" if server else tool_name,
                    arguments=arguments if isinstance(arguments, dict) else {"input": arguments},
                )
                blocks.append(block)
                tool_blocks[tool_id] = block
                if display:
                    display.on_tool_call(block)
                log_tool_call(self._logger, block)

            elif item_type == "file_change":
                block = ToolUse(id=tool_id, name="file_change", arguments=_file_change_arguments(item))
                blocks.append(block)
                tool_blocks[tool_id] = block
                if display:
                    display.on_tool_call(block)
                log_tool_call(self._logger, block)

            elif item_type == "web_search":
                # The started event carries no query (``""``, action
                # ``other``), so the block takes its place in the turn now and
                # its call is announced on completion, when there is one to show.
                block = ToolUse(id=tool_id, name="web_search", arguments=_web_search_arguments(item))
                blocks.append(block)
                tool_blocks[tool_id] = block
                self._open_web_searches[tool_id] = block

            elif item_type not in _KNOWN_ITEM_TYPES:
                self._note_unhandled_item(item_type, event_type)

        elif event_type in ("item.completed", "item.updated"):
            item = event.get("item", {})
            item_type = item.get("type")
            is_final = event_type == "item.completed"

            if item_type == "command_execution":
                tool_id = item.get("id", "")
                block = tool_blocks.get(tool_id)
                if block is None and is_final:
                    # Codex always starts a command first; a completion with no
                    # start is still a command that ran, so keep it.
                    block = ToolUse(
                        id=tool_id or str(uuid.uuid4()),
                        name="command_execution",
                        arguments={"command": item.get("command", "")},
                    )
                    blocks.append(block)
                    tool_blocks[block.id] = block
                    if display:
                        display.on_tool_call(block)
                    log_tool_call(self._logger, block)
                if block is not None:
                    output = item.get("aggregated_output")
                    if output is None:
                        output = item.get("output", "")
                    block.output = output
                    block.is_error = _command_failed(item)
                    if display and is_final:
                        display.on_tool_result(block)
                    if is_final:
                        log_tool_result(self._logger, block)

            elif item_type == "mcp_tool_call":
                tool_id = item.get("id", "")
                if tool_id in tool_blocks:
                    result = item.get("result")
                    error = item.get("error")
                    if result:
                        # Extract text from MCP content blocks
                        texts: list[str] = []
                        for c in result.get("content", []):
                            if isinstance(c, dict) and c.get("type") == "text":
                                texts.append(c.get("text", ""))
                            elif isinstance(c, str):
                                texts.append(c)
                        tool_blocks[tool_id].output = "\n".join(texts)
                    if error:
                        tool_blocks[tool_id].is_error = True
                        msg = error.get("message", str(error)) if isinstance(error, dict) else str(error)
                        tool_blocks[tool_id].output = msg
                    elif item.get("status") == "failed":
                        tool_blocks[tool_id].is_error = True
                    if display and is_final:
                        display.on_tool_result(tool_blocks[tool_id])
                    if is_final:
                        log_tool_result(self._logger, tool_blocks[tool_id])

            elif item_type == "file_change":
                # Codex emits a file change ONLY as ``item.completed``, once the
                # patch has applied or failed — there is no started event, so
                # the block is created here. The JSON carries paths and kinds,
                # never the diff body.
                tool_id = item.get("id", "")
                block = tool_blocks.get(tool_id)
                if block is None and is_final:
                    block = ToolUse(
                        id=tool_id or str(uuid.uuid4()),
                        name="file_change",
                        arguments=_file_change_arguments(item),
                    )
                    blocks.append(block)
                    tool_blocks[block.id] = block
                    if display:
                        display.on_tool_call(block)
                    log_tool_call(self._logger, block)
                if block is not None:
                    block.arguments = _file_change_arguments(item)
                    block.output = _file_change_output(item)
                    block.is_error = item.get("status") == "failed"
                    if display and is_final:
                        display.on_tool_result(block)
                    if is_final:
                        log_tool_result(self._logger, block)

            elif item_type == "reasoning" and is_final:
                text = item.get("text", "")
                if text:
                    block = ThinkingBlock(text=text)
                    blocks.append(block)
                    if display:
                        display.on_thinking(block)
                    log_thinking(self._logger, block)

            elif item_type == "agent_message" and is_final:
                text = item.get("text", "")
                if text:
                    block = TextBlock(text=text)
                    blocks.append(block)
                    if display:
                        display.on_text(block)
                    log_text(self._logger, block)

            elif item_type == "web_search" and is_final:
                self._complete_web_search(item, blocks, tool_blocks, display)

            elif item_type not in _KNOWN_ITEM_TYPES:
                self._note_unhandled_item(item_type, event_type)

        elif event_type == "turn.completed":
            return self._parse_usage(event)

        elif event_type in ("turn.failed", "error"):
            raw = event.get("message", event.get("error", "Unknown error"))
            if isinstance(raw, dict):
                error_msg = raw.get("message", raw.get("error", str(raw)))
            else:
                error_msg = str(raw)
            # Usage-limit errors are recoverable — surface as text so the
            # auto-wait loop in Session.send() can detect and retry.
            if detect_codex_usage_limit(error_msg) is not None:
                block = TextBlock(text=error_msg)
                blocks.append(block)
                if display:
                    display.on_text(block)
                log_text(self._logger, block)
            elif event_type == "error" and _TRANSIENT_STREAM_ERROR_RE.search(error_msg):
                # Codex emits stream-retry notices ("Reconnecting... 2/5 ...")
                # as `error` events while it reconnects on its own. Killing the
                # turn here would abort a session codex was about to recover;
                # if retries are exhausted codex follows up with turn.failed.
                if self._logger:
                    self._logger.warn(f"codex transient stream error, letting it retry: {error_msg}")
            else:
                if self._logger:
                    self._logger.error(f"codex turn failed: {error_msg}")
                raise RuntimeError(f"Codex turn failed: {error_msg}")

        return None

    def _complete_web_search(
        self,
        item: dict[str, Any],
        blocks: list[ContentBlock],
        tool_blocks: dict[str, ToolUse],
        display: Display | None,
    ) -> None:
        """Fill in a web search from its completion, creating it if it was never started."""
        tool_id = item.get("id") or str(uuid.uuid4())
        block = tool_blocks.get(tool_id)
        if block is None:
            block = ToolUse(id=tool_id, name="web_search")
            blocks.append(block)
            tool_blocks[tool_id] = block
        self._open_web_searches.pop(tool_id, None)

        block.arguments = _web_search_arguments(item)
        results = item.get("results")
        block.output = _web_search_output(results)
        # Absent on codex's legacy search path; kept as [] when the server
        # returned an empty list, since "searched, found nothing" is a fact.
        block.details = {"results": results} if results is not None else None
        block.is_error = False
        self._announce_tool(block, display)

    def _close_open_web_searches(self, display: Display | None) -> None:
        """Close out searches that started and never completed, as errors.

        ``ToolUse`` has no "incomplete" state and its ``is_error`` already means
        "this call did not produce a result"; codex emits no completion exactly
        when the search request fails, so an error is the accurate reading. The
        block stays in the turn so an audit still sees that a search happened.
        """
        for block in self._open_web_searches.values():
            block.output = WEB_SEARCH_INCOMPLETE
            block.is_error = True
            self._announce_tool(block, display)
        self._open_web_searches = {}

    def _announce_tool(self, block: ToolUse, display: Display | None) -> None:
        """Call and result, together, for a tool known only once it finished."""
        if display:
            display.on_tool_call(block)
            display.on_tool_result(block)
        log_tool_call(self._logger, block)
        log_tool_result(self._logger, block)

    def _note_unhandled_item(self, item_type: Any, event_type: Any) -> None:
        """Say once per session that codex emitted an item type caw does not map."""
        key = str(item_type)
        if key in self._unhandled_item_types:
            return
        self._unhandled_item_types.add(key)
        msg = f"codex emitted an item type caw does not record: {key!r} (on {event_type})"
        logger.warning(msg)
        if self._logger:
            self._logger.warn(msg)

    # ------------------------------------------------------------------
    # Usage parsing
    # ------------------------------------------------------------------

    @property
    def _effective_model(self) -> str:
        """The pinned model, else whichever one codex picked for itself.

        The lookup touches the filesystem, so it runs at most once per session:
        a hit is cached, and a miss (no rollout yet, or none that names a model)
        is remembered too rather than re-walking the rollout tree every turn.
        """
        if self._model:
            return self._model
        if not self._model_lookup_done and self._thread_id:
            path = _find_rollout(self._thread_id)
            self._detected_model = (_rollout_model(path) if path else None) or ""
            self._model_lookup_done = True
            if self._detected_model and self._logger:
                self._logger.info(f"codex ran model {self._detected_model} (from its rollout log)")
        return self._detected_model

    def _parse_usage(self, event: dict[str, Any]) -> UsageStats:
        # `input_tokens` is the whole prompt; the cached and cache-write counts
        # are disjoint subsets of it, billed at their own rates (a write costs
        # 1.25x plain input, a read 0.1x).  What's left after removing both is
        # what `input_tokens` means everywhere else in caw: uncached input.
        # `reasoning_output_tokens` needs no such handling — it is already part
        # of `output_tokens`.
        u = event.get("usage", {})
        raw_input = u.get("input_tokens", 0)
        cached = u.get("cached_input_tokens", 0)
        written = u.get("cache_write_input_tokens", 0)
        usage = UsageStats(
            input_tokens=max(raw_input - cached - written, 0),
            output_tokens=u.get("output_tokens", 0),
            cache_read_tokens=cached,
            cache_write_tokens=written,
        )
        usage.cost_usd = compute_cost("codex", self._effective_model, usage)
        return usage

    # ------------------------------------------------------------------
    # Trajectory / lifecycle
    # ------------------------------------------------------------------

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def resume_key(self) -> str | None:
        # codex resumes via `codex exec resume <thread_id>`.
        return self._thread_id

    @property
    def last_raw_output(self) -> str:
        return self._last_raw_output

    @property
    def trajectory(self) -> Trajectory:
        return Trajectory(
            agent="codex",
            model=self._effective_model,
            session_id=self._session_id,
            created_at=self._created_at,
            system_prompt=self._system_prompt or "",
            reasoning=self._reasoning or "",
            mcp_servers=list(self._mcp_servers),
            turns=list(self._turns),
            usage=self._total_usage,
            duration_ms=self._total_duration_ms,
            # thread_id is the codex-side resume key; persist it so the session
            # can be resumed in a new process (see CodexProvider.resume_session).
            metadata={"thread_id": self._thread_id} if self._thread_id else {},
        )

    def end(self) -> Trajectory:
        return self.trajectory


class CodexProvider(Provider):
    """Provider that delegates to the ``codex`` CLI."""

    # `sandbox` arrives from resolve_tool_restrictions; `extra_config` is
    # codex's own `-c key=value` passthrough, which the others have no
    # equivalent for.
    EXTRA_SESSION_OPTIONS = frozenset({"sandbox", "extra_config"})

    @property
    def name(self) -> str:
        return "codex"

    @property
    def binary_name(self) -> str:
        return "codex"

    def check_auth(self):
        from caw.health import codex_auth_signal

        return codex_auth_signal()

    def resolve_model(self, tier: ModelTier) -> str | None:
        from caw.config import get_model

        return get_model("codex", tier)

    def resolve_tool_restrictions(self, tools: ToolGroup) -> dict[str, Any]:
        if tools == ToolGroup.ALL:
            return {}
        if not tools:
            raise ValueError("ToolGroup must not be empty — at least one group is required.")

        has_exec = bool(tools & ToolGroup.EXEC)
        has_writer = bool(tools & ToolGroup.WRITER)
        has_reader = bool(tools & ToolGroup.READER)

        # Warn about groups that Codex cannot distinguish
        lost = []
        for group_name in ("PARALLEL", "WEB", "INTERACTION"):
            group = ToolGroup[group_name]
            if bool(tools & group) != bool(ToolGroup.ALL & group):
                lost.append(group_name)
        if lost:
            logger.warning(
                "Codex provider cannot enforce per-tool restrictions for %s; "
                "these distinctions are lost in sandbox-level mapping.",
                ", ".join(lost),
            )

        if has_exec:
            return {"sandbox": "danger-full-access"}
        if has_writer:
            return {"sandbox": "workspace-write"}
        if has_reader:
            return {"sandbox": "read-only"}

        # Fallback: some groups set but none of READER/WRITER/EXEC
        logger.warning("Codex: no file/exec groups enabled; defaulting to read-only sandbox.")
        return {"sandbox": "read-only"}

    def _limit_probe_kwargs(self) -> dict[str, Any]:
        return {"sandbox": "read-only"}

    def start_interactive(
        self, initial_prompt: str, mcp_servers: list[MCPServer], capture_bytes: int = 0, **kwargs: Any
    ) -> InteractiveResult:
        """Launch ``codex`` interactively (TUI) with an initial prompt.

        Invoking the bare ``codex`` binary with a positional prompt starts its
        full-screen interactive session.  We run it through a pty so the user
        drives the TUI directly while a copy of stdout is captured.

        The sandbox mapping mirrors the headless ``exec`` path (see
        ``CodexSession.send``): an explicit restrictive ``sandbox`` is passed
        through as ``--sandbox``; otherwise codex runs with approvals and the
        sandbox bypassed (``--dangerously-bypass-approvals-and-sandbox``).
        """
        from caw._pty import drive_interactive_pty

        cmd = ["codex"]

        model = kwargs.get("model")
        if model:
            cmd += ["-m", model]

        reasoning = kwargs.get("reasoning")
        if reasoning:
            cmd += ["-c", f'model_reasoning_effort="{reasoning}"']

        sandbox = kwargs.get("sandbox")
        if sandbox is None or sandbox == "danger-full-access":
            cmd += ["--dangerously-bypass-approvals-and-sandbox"]
        else:
            # The user is present in interactive mode, so codex's default
            # approval flow handles escalation; just set the sandbox policy.
            # (Unlike the headless `exec` path, the top-level TUI rejects
            # `--full-auto`.)
            cmd += ["--sandbox", sandbox]

        cmd += _build_mcp_config_args(mcp_servers)
        cmd += _build_extra_config_args(kwargs.get("extra_config") or {})

        # codex has no --system-prompt flag; prepend it like the headless path.
        system_prompt = kwargs.get("system_prompt")
        prompt = f"{system_prompt}\n\n{initial_prompt}" if system_prompt else initial_prompt
        cmd.append(prompt)

        return drive_interactive_pty(
            cmd,
            cwd=self.resolve_cwd(kwargs.get("cwd")),
            capture_bytes=capture_bytes,
        )

    def start_session(self, mcp_servers: list[MCPServer], **kwargs: Any) -> CodexSession:
        self.warn_unknown_options(kwargs)
        return CodexSession(
            mcp_servers=mcp_servers,
            model=kwargs.get("model"),
            system_prompt=kwargs.get("system_prompt"),
            session_id=kwargs.get("session_id"),
            reasoning=kwargs.get("reasoning"),
            sandbox=kwargs.get("sandbox"),
            cwd=self.resolve_cwd(kwargs.get("cwd")),
            extra_config=kwargs.get("extra_config"),
        )

    def resume_key_from_trajectory(self, trajectory: Trajectory) -> str | None:
        return trajectory.metadata.get("thread_id")

    def resume_session(
        self,
        mcp_servers: list[MCPServer],
        *,
        session_id: str,
        resume_key: str,
        trajectory: Trajectory | None = None,
        **kwargs: Any,
    ) -> CodexSession:
        self.warn_unknown_options(kwargs)
        session = CodexSession(
            mcp_servers=mcp_servers,
            model=kwargs.get("model") or (trajectory.model if trajectory else None),
            system_prompt=(trajectory.system_prompt if trajectory else None) or None,
            session_id=session_id,
            reasoning=(trajectory.reasoning if trajectory else None) or None,
            sandbox=kwargs.get("sandbox"),
            cwd=self.resolve_cwd(kwargs.get("cwd")),
            extra_config=kwargs.get("extra_config"),
        )
        # The codex CLI resumes via `codex exec resume <thread_id>`.
        session._thread_id = resume_key
        session._has_sent = True
        if trajectory is not None:
            session._restore_from_trajectory(trajectory)
        return session
