"""Claude Code's native ``Agent`` subagents: usage scope, harvest, attribution.

The bug these pin down: the CLI's ``result`` event reports ``usage`` for the
main thread only but ``total_cost_usd`` for the whole session, so a session that
fanned out to native subagents was recorded at full price against a fraction of
its real token count.
"""

from __future__ import annotations

import json

from caw.models import ToolUse, Trajectory, Turn, UsageStats
from caw.providers.claude_code import ClaudeCodeSession
from caw.providers.claude_transcript import allocate_cost, load_native_subagents

# ---------------------------------------------------------------------------
# _parse_usage: tokens and dollars must come from the same scope
# ---------------------------------------------------------------------------


def _result_event(**overrides):
    event = {
        "type": "result",
        "usage": {
            "input_tokens": 20,
            "output_tokens": 311,
            "cache_read_input_tokens": 43786,
            "cache_creation_input_tokens": 8102,
        },
        "modelUsage": {
            "claude-haiku-4-5-20251001": {
                "inputTokens": 996,
                "outputTokens": 834,
                "cacheReadInputTokens": 81282,
                "cacheCreationInputTokens": 27502,
                "costUSD": 0.0541817,
            }
        },
        "total_cost_usd": 0.0541817,
    }
    event.update(overrides)
    return event


def test_usage_is_session_wide_not_main_thread():
    """modelUsage covers the subagents that total_cost_usd already billed for."""
    usage = ClaudeCodeSession._parse_usage(_result_event())

    assert usage.output_tokens == 834  # not 311, the main thread's own
    assert usage.cache_read_tokens == 81282
    assert usage.cache_write_tokens == 27502
    assert usage.input_tokens == 996
    assert usage.cost_usd == 0.0541817


def test_model_usage_sums_across_models():
    event = _result_event(
        modelUsage={
            "claude-opus-5": {
                "outputTokens": 100,
                "inputTokens": 1,
                "cacheReadInputTokens": 10,
                "cacheCreationInputTokens": 5,
            },
            "claude-haiku-4-5": {
                "outputTokens": 20,
                "inputTokens": 2,
                "cacheReadInputTokens": 3,
                "cacheCreationInputTokens": 4,
            },
        }
    )
    usage = ClaudeCodeSession._parse_usage(event)

    assert (usage.input_tokens, usage.output_tokens) == (3, 120)
    assert (usage.cache_read_tokens, usage.cache_write_tokens) == (13, 9)


def test_falls_back_to_main_thread_usage_without_model_usage():
    """A CLI old enough not to emit modelUsage still yields the old numbers."""
    event = _result_event()
    del event["modelUsage"]
    usage = ClaudeCodeSession._parse_usage(event)

    assert usage.output_tokens == 311
    assert usage.cost_usd == 0.0541817


# ---------------------------------------------------------------------------
# total_usage: a nested subagent is a slice, not an addition
# ---------------------------------------------------------------------------


def _traj_with_child(child: Trajectory) -> Trajectory:
    tool = ToolUse(id="toolu_1", name="Agent", subagent_trajectory=child)
    return Trajectory(
        agent="claude_code", turns=[Turn(input="go", output=[tool])], usage=UsageStats(output_tokens=100, cost_usd=1.0)
    )


def test_total_usage_skips_a_subagent_already_in_the_parent():
    child = Trajectory(agent="Explore", usage=UsageStats(output_tokens=40, cost_usd=0.4), usage_in_parent=True)
    parent = _traj_with_child(child)

    assert parent.total_usage.output_tokens == 100
    assert parent.total_usage.cost_usd == 1.0


def test_total_usage_still_adds_a_separately_billed_subagent():
    child = Trajectory(agent="worker", usage=UsageStats(output_tokens=40, cost_usd=0.4))
    parent = _traj_with_child(child)

    assert parent.total_usage.output_tokens == 140
    assert parent.total_usage.cost_usd == 1.4


def test_usage_in_parent_round_trips_and_stays_off_the_wire_when_false():
    child = Trajectory(agent="Explore", usage_in_parent=True)
    parent = _traj_with_child(child)

    payload = json.loads(json.dumps(parent.to_dict()))
    assert "usage_in_parent" not in payload
    assert payload["turns"][0]["output"][0]["subagent_trajectory"]["usage_in_parent"] is True
    assert Trajectory.from_dict(payload).turns[0].output[0].subagent_trajectory.usage_in_parent is True


# ---------------------------------------------------------------------------
# Harvesting the transcripts the CLI leaves on disk
# ---------------------------------------------------------------------------

SESSION = "11111111-2222-3333-4444-555555555555"


def _assistant_row(message_id, model, content, usage=None):
    row = {
        "type": "assistant",
        "isSidechain": True,
        "timestamp": "2026-08-24T01:00:00Z",
        "message": {"id": message_id, "model": model, "role": "assistant", "content": content},
    }
    if usage is not None:
        row["message"]["usage"] = usage
    return row


def _write_subagent(subdir, agent_id, meta, rows):
    (subdir / f"agent-{agent_id}.meta.json").write_text(json.dumps(meta))
    (subdir / f"agent-{agent_id}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def _fixture(tmp_path):
    subdir = tmp_path / "projects" / "-some-slug" / SESSION / "subagents"
    subdir.mkdir(parents=True)

    # One message written across three rows: the first two carry the
    # message_start snapshot (output_tokens a placeholder), the last the real
    # figures.  Summing rows triples it; taking the first undercounts output 50x.
    snapshot = {
        "input_tokens": 5,
        "output_tokens": 6,
        "cache_read_input_tokens": 1000,
        "cache_creation_input_tokens": 200,
    }
    final = {**snapshot, "output_tokens": 300}
    _write_subagent(
        subdir,
        "aaa",
        {"agentType": "general-purpose", "description": "read the diffs", "toolUseId": "toolu_parent", "spawnDepth": 1},
        [
            {"type": "user", "isSidechain": True, "message": {"role": "user", "content": "shard the pool"}},
            _assistant_row("msg_1", "claude-opus-5", [{"type": "text", "text": "on it"}], snapshot),
            _assistant_row(
                "msg_1",
                "claude-opus-5",
                [{"type": "tool_use", "id": "toolu_nested", "name": "Agent", "input": {"prompt": "dig"}}],
                snapshot,
            ),
            _assistant_row(
                "msg_1",
                "claude-opus-5",
                [{"type": "tool_use", "id": "toolu_read", "name": "Read", "input": {"file_path": "/a"}}],
                final,
            ),
            {
                "type": "user",
                "isSidechain": True,
                "message": {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "toolu_read", "content": "file body"}],
                },
            },
            _assistant_row("msg_2", "claude-opus-5", [{"type": "text", "text": "done"}], {"output_tokens": 50}),
        ],
    )
    _write_subagent(
        subdir,
        "bbb",
        {
            "agentType": "Explore",
            "description": "dig",
            "toolUseId": "toolu_nested",
            "parentAgentId": "aaa",
            "spawnDepth": 2,
        },
        [
            {"type": "user", "isSidechain": True, "message": {"role": "user", "content": "dig"}},
            _assistant_row("msg_3", "claude-opus-5", [{"type": "text", "text": "found it"}], {"output_tokens": 7}),
        ],
    )
    return tmp_path / "projects"


def test_harvest_keys_subagents_by_the_tool_call_that_spawned_them(tmp_path):
    roots = load_native_subagents(SESSION, projects_dir=_fixture(tmp_path))

    assert list(roots) == ["toolu_parent"]
    traj = roots["toolu_parent"]
    assert traj.agent == "general-purpose"
    assert traj.model == "claude-opus-5"
    assert traj.metadata["description"] == "read the diffs"
    assert traj.usage_in_parent is True


def test_harvest_pairs_tool_results_and_nests_deeper_agents(tmp_path):
    traj = load_native_subagents(SESSION, projects_dir=_fixture(tmp_path))["toolu_parent"]

    tools = {b.name: b for turn in traj.turns for b in turn.output if isinstance(b, ToolUse)}
    assert tools["Read"].output == "file body"
    assert tools["Agent"].subagent_trajectory is not None
    assert tools["Agent"].subagent_trajectory.agent == "Explore"
    assert tools["Agent"].subagent_trajectory.metadata["spawn_depth"] == 2
    assert traj.turns[0].input == "shard the pool"


def test_harvest_counts_a_message_once_at_its_final_figures(tmp_path):
    """Rows restate a message's usage and revise it; last row wins, once."""
    traj = load_native_subagents(SESSION, projects_dir=_fixture(tmp_path))["toolu_parent"]

    assert traj.usage.output_tokens == 350  # 300 + 50, not 312 and not 912
    assert traj.usage.cache_read_tokens == 1000  # not 3000
    assert traj.usage.input_tokens == 5


def test_harvest_is_quiet_when_the_session_left_nothing_behind(tmp_path):
    assert load_native_subagents(SESSION, projects_dir=tmp_path / "projects") == {}
    assert load_native_subagents("", projects_dir=tmp_path) == {}


def test_harvest_skips_a_transcript_over_the_size_cap(tmp_path, monkeypatch):
    monkeypatch.setenv("CAW_NATIVE_SUBAGENT_MAX_BYTES", "10")
    assert load_native_subagents(SESSION, projects_dir=_fixture(tmp_path)) == {}


def test_harvest_can_be_turned_off(tmp_path, monkeypatch):
    monkeypatch.setenv("CAW_NATIVE_SUBAGENTS", "0")
    assert load_native_subagents(SESSION, projects_dir=_fixture(tmp_path)) == {}


# ---------------------------------------------------------------------------
# Cost attribution: a share of the one number the CLI billed
# ---------------------------------------------------------------------------


def test_allocated_cost_never_exceeds_the_session_total(tmp_path):
    roots = load_native_subagents(SESSION, projects_dir=_fixture(tmp_path))
    total = UsageStats(output_tokens=1000, cache_read_tokens=5000, cost_usd=10.0)

    allocate_cost(total, list(roots.values()))

    parent = roots["toolu_parent"]
    nested = parent.turns[0].output[1].subagent_trajectory
    assert 0 < parent.usage.cost_usd < 10.0
    assert 0 < nested.usage.cost_usd < parent.usage.cost_usd
    assert parent.usage.cost_usd + nested.usage.cost_usd < 10.0
    assert parent.metadata["cost_basis"] == "allocated"


def test_allocation_declines_when_the_transcripts_outweigh_the_session(tmp_path):
    """Bad numbers should read as no attribution, never as a bigger bill."""
    roots = load_native_subagents(SESSION, projects_dir=_fixture(tmp_path))
    allocate_cost(UsageStats(output_tokens=1, cost_usd=10.0), list(roots.values()))

    assert roots["toolu_parent"].usage.cost_usd == 0.0


def test_allocation_is_a_noop_without_a_cost():
    child = Trajectory(agent="Explore", usage=UsageStats(output_tokens=10), usage_in_parent=True)
    allocate_cost(UsageStats(output_tokens=100), [child])

    assert child.usage.cost_usd == 0.0


# ---------------------------------------------------------------------------
# The provider wiring: a turn's Agent calls carry their subagent
# ---------------------------------------------------------------------------


def _session_with_agent_call(tmp_path, monkeypatch):
    _fixture(tmp_path)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    session = ClaudeCodeSession(mcp_servers=[], session_id=SESSION)
    call = ToolUse(id="toolu_parent", name="Agent", output="Async agent launched successfully")
    turn = Turn(
        input="go", output=[call], usage=UsageStats(output_tokens=5000, cache_read_tokens=90000, cost_usd=44.25)
    )
    session._turns.append(turn)
    return session, turn, call


def test_send_attaches_the_subagent_to_its_agent_call(tmp_path, monkeypatch):
    session, turn, call = _session_with_agent_call(tmp_path, monkeypatch)

    session._attach_native_subagents([turn])

    assert call.subagent_trajectory is not None
    assert call.subagent_trajectory.agent == "general-purpose"
    assert 0 < call.subagent_trajectory.usage.cost_usd < turn.usage.cost_usd


def test_the_parents_total_usage_does_not_grow_when_a_subagent_is_attached(tmp_path, monkeypatch):
    """The whole point: attribution must not restate the bill."""
    session, turn, call = _session_with_agent_call(tmp_path, monkeypatch)

    session._attach_native_subagents([turn])
    traj = session.trajectory

    assert traj.total_usage.cost_usd == traj.usage.cost_usd
    assert traj.total_usage.output_tokens == traj.usage.output_tokens


def test_end_refreshes_a_harvest_but_leaves_a_caw_subagent_alone(tmp_path, monkeypatch):
    session, turn, call = _session_with_agent_call(tmp_path, monkeypatch)
    session._attach_native_subagents([turn])
    first = call.subagent_trajectory

    session.end()
    assert call.subagent_trajectory is not first  # re-read from disk
    assert call.subagent_trajectory.agent == "general-purpose"

    own = Trajectory(agent="caw-subagent")
    call.subagent_trajectory = own
    session.end()
    assert call.subagent_trajectory is own
