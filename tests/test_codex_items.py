"""Codex commands and file changes survive into the trajectory with their content.

Fixture shapes follow ``codex-rs/exec/src/exec_events.rs`` (codex-cli 0.166):
a command's output is ``aggregated_output`` and ``exit_code`` is ``None`` for a
command codex closed at turn end; a file change is emitted ONLY as
``item.completed`` (no started event) and carries paths and kinds, never a diff.
"""

from __future__ import annotations

import json
import os
import stat
import sys

from caw.models import ToolUse
from caw.providers.codex import CodexSession
from caw.storage import SessionStore


def _feed(lines):
    session = CodexSession(mcp_servers=[])
    blocks: list = []
    tool_blocks: dict = {}
    for line in lines:
        session._process_event(line, blocks, tool_blocks, None)
    return blocks


def _cmd(event_type, *, output="", exit_code=None, status="in_progress"):
    return {
        "type": event_type,
        "item": {
            "id": "item_1",
            "type": "command_execution",
            "command": "bash -lc 'echo hello'",
            "aggregated_output": output,
            "exit_code": exit_code,
            "status": status,
        },
    }


def _patch(status="completed", changes=None):
    return {
        "type": "item.completed",
        "item": {
            "id": "item_2",
            "type": "file_change",
            "changes": changes
            if changes is not None
            else [{"path": "/tmp/s/note.txt", "kind": "add"}, {"path": "/tmp/s/a.c", "kind": "update"}],
            "status": status,
        },
    }


class TestCommandExecution:
    def test_output_is_recorded(self):
        blocks = _feed(
            [_cmd("item.started"), _cmd("item.completed", output="hello\n", exit_code=0, status="completed")]
        )
        assert len(blocks) == 1
        assert blocks[0].name == "command_execution"
        assert blocks[0].arguments == {"command": "bash -lc 'echo hello'"}
        assert blocks[0].output == "hello\n"
        assert blocks[0].is_error is False

    def test_nonzero_exit_is_error_and_keeps_output(self):
        blocks = _feed([_cmd("item.started"), _cmd("item.completed", output="boom\n", exit_code=3, status="failed")])
        assert blocks[0].output == "boom\n"
        assert blocks[0].is_error is True

    def test_closed_at_turn_end_without_exit_is_not_error(self):
        blocks = _feed(
            [_cmd("item.started"), _cmd("item.completed", output="partial", exit_code=None, status="completed")]
        )
        assert blocks[0].output == "partial"
        assert blocks[0].is_error is False

    def test_declined_is_error(self):
        blocks = _feed([_cmd("item.started"), _cmd("item.completed", exit_code=None, status="declined")])
        assert blocks[0].is_error is True

    def test_completion_without_start_is_kept(self):
        blocks = _feed([_cmd("item.completed", output="x", exit_code=0, status="completed")])
        assert len(blocks) == 1
        assert blocks[0].output == "x"

    def test_legacy_output_field_still_read(self):
        ev = _cmd("item.completed", exit_code=0, status="completed")
        del ev["item"]["aggregated_output"]
        ev["item"]["output"] = "old"
        blocks = _feed([_cmd("item.started"), ev])
        assert blocks[0].output == "old"


class TestFileChange:
    def test_completed_only_event_is_recorded(self):
        blocks = _feed([_patch()])
        assert len(blocks) == 1
        b = blocks[0]
        assert b.name == "file_change"
        assert b.arguments == {
            "changes": [{"path": "/tmp/s/note.txt", "kind": "add"}, {"path": "/tmp/s/a.c", "kind": "update"}]
        }
        assert b.output == "add /tmp/s/note.txt\nupdate /tmp/s/a.c"
        assert b.is_error is False

    def test_failed_patch_is_error(self):
        blocks = _feed([_patch(status="failed")])
        assert blocks[0].is_error is True
        assert blocks[0].output.endswith("(patch failed)")

    def test_empty_changes(self):
        blocks = _feed([_patch(changes=[])])
        assert blocks[0].output == "(no files reported)"

    def test_several_patches_each_recorded(self):
        a = _patch()
        b = _patch(changes=[{"path": "/tmp/s/b.c", "kind": "delete"}])
        b["item"]["id"] = "item_5"
        blocks = _feed([a, b])
        assert [blk.output for blk in blocks] == ["add /tmp/s/note.txt\nupdate /tmp/s/a.c", "delete /tmp/s/b.c"]


def test_end_to_end_into_the_saved_trajectory(tmp_path, monkeypatch):
    """Through ``send`` against a fake CLI, then onto disk."""
    lines = [
        {"type": "thread.started", "thread_id": "th-1"},
        _cmd("item.started"),
        _cmd("item.completed", output="hello\n", exit_code=0, status="completed"),
        _patch(),
        {"type": "item.completed", "item": {"id": "item_9", "type": "agent_message", "text": "done"}},
        {"type": "turn.completed", "usage": {"input_tokens": 1, "cached_input_tokens": 0, "output_tokens": 1}},
    ]
    fake = tmp_path / "bin" / "codex"
    fake.parent.mkdir()
    payload = "\n".join(json.dumps(x) for x in lines) + "\n"
    fake.write_text(f"#!{sys.executable}\nimport sys\nsys.stdout.write({payload!r})\nsys.stdout.flush()\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{fake.parent}{os.pathsep}{os.environ['PATH']}")

    session = CodexSession(mcp_servers=[], model="gpt-test")
    turn = session.send("go")
    assert [b.name for b in turn.output if isinstance(b, ToolUse)] == ["command_execution", "file_change"]

    store = SessionStore(tmp_path / "data", session.session_id)
    store.append_turn(turn, session.trajectory, raw_output=session.last_raw_output)
    saved = json.loads((store.session_dir / "trajectory.json").read_text())
    tools = [b for b in saved["turns"][0]["output"] if b["type"] == "tool_use"]
    assert tools[0]["output"] == "hello\n"
    assert tools[1]["arguments"]["changes"][0] == {"path": "/tmp/s/note.txt", "kind": "add"}
    assert tools[1]["output"].startswith("add /tmp/s/note.txt")
