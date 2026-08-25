"""Harvest Claude Code's *native* subagent transcripts off disk.

The ``claude`` CLI's own ``Agent`` tool runs a subagent **inside the parent's
CLI session**.  Its tokens and its dollars are already inside the parent
``result`` event (``modelUsage`` / ``total_cost_usd``), but the only thing the
parent's *stream* says about it is a one-line "Async agent launched
successfully" tool result naming an ``agentId`` — so without this module a
fan-out is a number with no story behind it.

The CLI does persist every sidechain in full, one pair of files per subagent::

    <config>/projects/<slug>/<session-id>/subagents/agent-<agentId>.jsonl
                                                   /agent-<agentId>.meta.json

This module turns those back into :class:`Trajectory` objects and hangs each one
off the ``ToolUse`` block that spawned it (``meta.toolUseId``), nesting a
depth-2 agent under the depth-1 agent that launched it.

Two things to know about the numbers it produces:

* A harvested ``usage`` is a **slice** of the parent's, never an addition to it.
  Every trajectory built here carries ``usage_in_parent=True`` so
  :attr:`Trajectory.total_usage` skips it instead of double-counting.
* Older CLI builds persist a sidechain assistant message's usage as the
  ``message_start`` snapshot, whose ``output_tokens`` is a placeholder (1-6
  tokens for a full message).  Input and cache counts are reliable throughout.
  So treat a harvested token count as best-effort *attribution* and the parent
  turn's own ``usage`` as the truth — which is exactly how the two are wired.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from caw.models import ContentBlock, TextBlock, ThinkingBlock, ToolUse, Trajectory, Turn, UsageStats

logger = logging.getLogger(__name__)

#: Set to "0"/"false" to skip the harvest entirely.
CAW_NATIVE_SUBAGENTS = "CAW_NATIVE_SUBAGENTS"
#: Per-transcript size ceiling; a bigger sidechain is counted but not inlined.
CAW_NATIVE_SUBAGENT_MAX_BYTES = "CAW_NATIVE_SUBAGENT_MAX_BYTES"

_DEFAULT_MAX_BYTES = 32 * 1024 * 1024

#: Price *ratios* within the Claude family, relative to the base input rate:
#: output is 5x, cache read 0.1x, 5-minute cache write 1.25x — the same
#: multipliers on every Claude 5 / 4.5 model.  They are used only to divide a
#: dollar total the CLI itself computed among the threads that produced it;
#: nothing here asserts a price, so no table can go stale (which is the failure
#: mode a real price table has).
_COST_WEIGHTS = (
    ("input_tokens", 1.0),
    ("output_tokens", 5.0),
    ("cache_read_tokens", 0.1),
    ("cache_write_tokens", 1.25),
)


def native_subagents_enabled() -> bool:
    """Whether to harvest at all (``CAW_NATIVE_SUBAGENTS=0`` turns it off)."""
    return os.environ.get(CAW_NATIVE_SUBAGENTS, "1").strip().lower() not in {"0", "false", "no"}


def _max_bytes() -> int:
    raw = os.environ.get(CAW_NATIVE_SUBAGENT_MAX_BYTES, "")
    try:
        return int(raw) if raw.strip() else _DEFAULT_MAX_BYTES
    except ValueError:
        return _DEFAULT_MAX_BYTES


def claude_projects_dir() -> Path:
    """The CLI's per-project transcript root, honouring ``CLAUDE_CONFIG_DIR``."""
    config = os.environ.get("CLAUDE_CONFIG_DIR") or os.path.join(os.path.expanduser("~"), ".claude")
    return Path(config) / "projects"


def find_subagent_dir(session_id: str, *, projects_dir: Path | None = None) -> Path | None:
    """Locate ``projects/*/<session_id>/subagents``, or ``None`` if there is none.

    Globbed rather than derived: the slug is a transform of the cwd whose exact
    rules are the CLI's business, and the session id is unique anyway.
    """
    if not session_id:
        return None
    root = projects_dir or claude_projects_dir()
    try:
        for candidate in root.glob(f"*/{session_id}/subagents"):
            if candidate.is_dir():
                return candidate
    except OSError:
        return None
    return None


# --- transcript -> trajectory ----------------------------------------------


def _blocks_from_message(msg: dict[str, Any]) -> list[ContentBlock]:
    out: list[ContentBlock] = []
    for block in msg.get("content", []) or []:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "text" and block.get("text"):
            out.append(TextBlock(text=block["text"]))
        elif btype == "thinking" and block.get("thinking"):
            out.append(ThinkingBlock(text=block["thinking"]))
        elif btype == "tool_use":
            out.append(ToolUse(id=block.get("id", ""), name=block.get("name", ""), arguments=block.get("input", {})))
    return out


def _tool_result_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
        return "\n".join(p for p in parts if p) or json.dumps(content)
    return "" if content is None else json.dumps(content)


def _usage_from_message(msg: dict[str, Any]) -> UsageStats:
    u = msg.get("usage") or {}
    return UsageStats(
        input_tokens=u.get("input_tokens", 0) or 0,
        output_tokens=u.get("output_tokens", 0) or 0,
        cache_read_tokens=u.get("cache_read_input_tokens", 0) or 0,
        cache_write_tokens=u.get("cache_creation_input_tokens", 0) or 0,
    )


def _parse_transcript(path: Path) -> tuple[list[Turn], UsageStats, str, str, str]:
    """Read one sidechain ``.jsonl`` into ``(turns, usage, model, created, completed)``.

    A ``user`` row carrying tool_result blocks is a *result*, not a prompt; only
    a plain-text ``user`` row opens a new turn.

    Usage is counted **once per ``message.id``, taking the last row that carries
    it**.  The CLI writes one row per content block and repeats the message's
    usage on each, so summing rows inflates every count; and the earlier rows
    hold the ``message_start`` snapshot, whose ``output_tokens`` is a
    single-digit placeholder — the real count only lands on the final row.  Some
    older CLI builds never write that final row for a sidechain, which is why a
    harvested token count is attribution and the parent's ``usage`` is truth.
    """
    turns: list[Turn] = []
    model = ""
    first_ts = ""
    last_ts = ""
    usage_by_message: dict[str, UsageStats] = {}

    blocks: list[ContentBlock] = []
    tool_blocks: dict[str, ToolUse] = {}
    turn_input = ""

    def flush() -> None:
        nonlocal blocks, tool_blocks
        if blocks or turn_input:
            turns.append(Turn(input=turn_input, output=blocks, usage=UsageStats()))
        blocks = []
        tool_blocks = {}

    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            ts = row.get("timestamp") or ""
            if ts:
                first_ts = first_ts or ts
                last_ts = ts
            rtype = row.get("type")
            msg = row.get("message") or {}

            if rtype == "assistant":
                model = model or (msg.get("model") or "")
                if isinstance(msg.get("usage"), dict):
                    usage_by_message[msg.get("id") or ""] = _usage_from_message(msg)
                for block in _blocks_from_message(msg):
                    blocks.append(block)
                    if isinstance(block, ToolUse):
                        tool_blocks[block.id] = block

            elif rtype == "user":
                content = msg.get("content")
                results = (
                    [b for b in content if isinstance(b, dict) and b.get("type") == "tool_result"]
                    if isinstance(content, list)
                    else []
                )
                if results:
                    for res in results:
                        tool = tool_blocks.get(res.get("tool_use_id", ""))
                        if tool is not None:
                            tool.output = _tool_result_text(res.get("content"))
                            tool.is_error = bool(res.get("is_error"))
                    continue
                flush()
                turn_input = content if isinstance(content, str) else _tool_result_text(content)

    flush()
    usage = UsageStats()
    for per_message in usage_by_message.values():
        usage = usage + per_message
    return turns, usage, model, first_ts, last_ts


def _load_one(jsonl: Path, meta: dict[str, Any], agent_id: str) -> Trajectory:
    turns, usage, model, created, completed = _parse_transcript(jsonl)
    return Trajectory(
        agent=meta.get("agentType") or "Agent",
        model=model,
        session_id=agent_id,
        created_at=created,
        completed_at=completed,
        turns=turns,
        usage=usage,
        usage_in_parent=True,
        metadata={
            k: v
            for k, v in {
                "native_subagent": True,
                "agent_id": agent_id,
                "agent_type": meta.get("agentType") or "",
                "description": meta.get("description") or "",
                "spawn_depth": meta.get("spawnDepth"),
                "usage_source": "transcript",
            }.items()
            if v not in (None, "")
        },
    )


def load_native_subagents(session_id: str, *, projects_dir: Path | None = None) -> dict[str, Trajectory]:
    """Every native subagent of *session_id*, keyed by the ``tool_use`` id that spawned it.

    Nested agents are attached to their spawning ``ToolUse`` inside the parent
    subagent's trajectory, so only the depth-1 agents come back in the mapping.
    """
    if not native_subagents_enabled():
        return {}
    subdir = find_subagent_dir(session_id, projects_dir=projects_dir)
    if subdir is None:
        return {}

    limit = _max_bytes()
    by_agent: dict[str, Trajectory] = {}
    parent_of: dict[str, str] = {}
    tool_use_of: dict[str, str] = {}

    for meta_path in sorted(subdir.glob("agent-*.meta.json")):
        agent_id = meta_path.name[len("agent-") : -len(".meta.json")]
        jsonl = meta_path.with_name(f"agent-{agent_id}.jsonl")
        try:
            meta = json.loads(meta_path.read_text())
            size = jsonl.stat().st_size
        except (OSError, json.JSONDecodeError):
            continue
        if size > limit:
            logger.warning("skipping subagent transcript %s: %d bytes over the %d cap", jsonl.name, size, limit)
            continue
        try:
            traj = _load_one(jsonl, meta if isinstance(meta, dict) else {}, agent_id)
        except OSError:
            continue
        by_agent[agent_id] = traj
        if isinstance(meta, dict):
            if meta.get("parentAgentId"):
                parent_of[agent_id] = str(meta["parentAgentId"])
            if meta.get("toolUseId"):
                tool_use_of[agent_id] = str(meta["toolUseId"])

    # Nest children into their parent's own Agent tool calls; whatever is left
    # unclaimed belongs to the main thread.
    roots: dict[str, Trajectory] = {}
    for agent_id, traj in by_agent.items():
        tool_use_id = tool_use_of.get(agent_id)
        if not tool_use_id:
            continue
        parent = by_agent.get(parent_of.get(agent_id, ""))
        if parent is None:
            roots[tool_use_id] = traj
            continue
        for turn in parent.turns:
            for block in turn.output:
                if isinstance(block, ToolUse) and block.id == tool_use_id:
                    block.subagent_trajectory = traj
    return roots


# --- cost attribution -------------------------------------------------------


def _weight(usage: UsageStats) -> float:
    return sum(getattr(usage, field) * mult for field, mult in _COST_WEIGHTS)


def _walk(traj: Trajectory) -> list[Trajectory]:
    found = [traj]
    for turn in traj.turns:
        for block in turn.output:
            if isinstance(block, ToolUse) and block.subagent_trajectory:
                found.extend(_walk(block.subagent_trajectory))
    return found


def allocate_cost(total_usage: UsageStats, subagents: list[Trajectory]) -> None:
    """Split *total_usage*'s dollars over the subagent trees, in place.

    The CLI bills one session, so a per-subagent dollar figure can only ever be
    a share of that one number.  The share is each thread's tokens under the
    Claude family's fixed rate ratios (see ``_COST_WEIGHTS``); the main thread
    keeps the remainder, which stays where it already is — on the parent turn.

    No-op when the arithmetic would be a guess rather than a split: no cost, or
    a transcript claiming more weight than the whole session had.
    """
    if not subagents or total_usage.cost_usd <= 0:
        return
    every = [t for root in subagents for t in _walk(root)]
    weights = [_weight(t.usage) for t in every]
    total_weight = _weight(total_usage)
    if total_weight <= 0 or sum(weights) > total_weight:
        return
    for traj, weight in zip(every, weights):
        traj.usage.cost_usd = total_usage.cost_usd * weight / total_weight
        traj.metadata["cost_basis"] = "allocated"
