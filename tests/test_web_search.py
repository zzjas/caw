"""Web searches survive into the trajectory, for codex and for Claude Code.

Trajectories are used to audit whether an agent looked something up online, so
a search that vanishes from the record is indistinguishable from one that never
happened. The codex fixtures are real ``codex exec --json`` lines (codex-cli
0.166, results trimmed); note the duplicated ``id`` key in each item, which
``json.loads`` resolves to the last one, the stable ``exec-…`` id. The Claude
fixtures are real ``claude -p --output-format stream-json`` lines (2.1.318,
signatures and usage trimmed) plus the API's documented server-tool shapes.
"""

from __future__ import annotations

import json
import os
import stat
import sys

import pytest

from caw.models import ToolUse, Trajectory, Turn
from caw.providers.claude_code import ClaudeCodeSession
from caw.providers.claude_transcript import _parse_transcript
from caw.providers.claudep import ClaudePSession
from caw.providers.codex import WEB_SEARCH_INCOMPLETE, CodexSession
from caw.storage import SessionStore

# -- codex fixtures -----------------------------------------------------------

SEARCH_STARTED = (
    '{"type":"item.started","item":{"id":"item_0","type":"web_search",'
    '"id":"exec-9aeaf635-51b7-4014-b009-f27c36607e32","query":"","action":{"type":"other"}}}'
)
SEARCH_COMPLETED = (
    '{"type":"item.completed","item":{"id":"item_0","type":"web_search",'
    '"id":"exec-9aeaf635-51b7-4014-b009-f27c36607e32","query":"python 3.12 release notes",'
    '"action":{"type":"search","query":"python 3.12 release notes"},"results":['
    '{"type":"text_result","domain":"www.python.org","ref_id":"turn0search0",'
    '"snippet":"Python 3.12.11 June 3, 2025 Download Release notes",'
    '"title":"Download Python | Python.org","url":"https://www.python.org/getit/"},'
    '{"type":"text_result","domain":"docs.python.org","ref_id":"turn0search1",'
    '"snippet":"Python 3.12 is a stable release of the Python programming language, with a mix of '
    'changes to the language and the standard library.",'
    '"title":"What’s New In Python 3.12 — Python 3.15.2 documentation",'
    '"url":"https://docs.python.org/3/whatsnew/3.12.html"}]}}'
)
FIND_COMPLETED = (
    '{"type":"item.completed","item":{"id":"item_0","type":"web_search",'
    '"id":"exec-1e2f0c0d-6a90-48e4-afba-b82ff3f2659a",'
    '"query":"\'PEP\' in https://docs.python.org/3/whatsnew/3.12.html",'
    '"action":{"type":"find_in_page","url":"https://docs.python.org/3/whatsnew/3.12.html","pattern":"PEP"},'
    '"results":[{"type":"text_result","domain":"docs.python.org","ref_id":"turn0view0",'
    '"snippet":"Total lines: 1695","thumbnail_url":"https://images.openai.com/static-rsc-1/x",'
    '"title":"What’s New In Python 3.12 — Python 3.15.2 documentation",'
    '"url":"https://docs.python.org/3/whatsnew/3.12.html"}]}}'
)
EMPTY_STARTED = (
    '{"type":"item.started","item":{"id":"item_1","type":"web_search",'
    '"id":"exec-58c78d3f-dffd-470c-8b45-1cda260537d5","query":"","action":{"type":"other"}}}'
)
EMPTY_COMPLETED = (
    '{"type":"item.completed","item":{"id":"item_1","type":"web_search",'
    '"id":"exec-58c78d3f-dffd-470c-8b45-1cda260537d5","query":"python logo",'
    '"action":{"type":"search","query":"python logo"},"results":[]}}'
)
OPEN_STARTED = (
    '{"type":"item.started","item":{"id":"item_2","type":"web_search",'
    '"id":"exec-771e5b14-1768-46af-85bb-80418454d3a3","query":"","action":{"type":"other"}}}'
)
AGENT_MESSAGE = '{"type":"item.completed","item":{"id":"item_3","type":"agent_message","text":"done"}}'
TURN_COMPLETED = (
    '{"type":"turn.completed","usage":{"input_tokens":52845,"cached_input_tokens":36352,'
    '"cache_write_input_tokens":0,"output_tokens":174,"reasoning_output_tokens":0}}'
)


class _Display:
    def __init__(self):
        self.events: list[tuple[str, str]] = []

    def on_tool_call(self, block):
        self.events.append(("call", block.name))

    def on_tool_result(self, block):
        self.events.append(("result", block.name))

    def __getattr__(self, name):  # every other hook is a no-op here
        return lambda *a, **k: None


class _Logger:
    def __init__(self):
        self.infos: list[str] = []
        self.warnings: list[str] = []

    def info(self, message: str) -> None:
        self.infos.append(message)

    def warn(self, message: str) -> None:
        self.warnings.append(message)

    def error(self, message: str) -> None: ...


def _feed(session, lines, blocks=None, tool_blocks=None, display=None):
    blocks = [] if blocks is None else blocks
    tool_blocks = {} if tool_blocks is None else tool_blocks
    for line in lines:
        session._process_event(json.loads(line), blocks, tool_blocks, display)
    return blocks


class TestCodexWebSearch:
    def test_the_duplicated_id_key_resolves_to_the_stable_one(self):
        assert json.loads(SEARCH_STARTED)["item"]["id"] == json.loads(SEARCH_COMPLETED)["item"]["id"]

    def test_started_then_completed_is_one_block(self):
        session = CodexSession(mcp_servers=[])
        logger = _Logger()
        session.set_logger(logger)
        display = _Display()
        blocks = _feed(session, [SEARCH_STARTED, SEARCH_COMPLETED], display=display)

        assert len(blocks) == 1
        block = blocks[0]
        assert isinstance(block, ToolUse)
        assert block.id == "exec-9aeaf635-51b7-4014-b009-f27c36607e32"
        assert block.name == "web_search"
        assert block.arguments == {
            "query": "python 3.12 release notes",
            "action": {"type": "search", "query": "python 3.12 release notes"},
        }
        assert not block.is_error
        assert block.output.splitlines() == [
            "turn0search0 | Download Python | Python.org | https://www.python.org/getit/ | "
            "Python 3.12.11 June 3, 2025 Download Release notes",
            "turn0search1 | What’s New In Python 3.12 — Python 3.15.2 documentation | "
            "https://docs.python.org/3/whatsnew/3.12.html | Python 3.12 is a stable release of the Python "
            "programming language, with a mix of changes to the language and the standard library.",
        ]
        assert [r["ref_id"] for r in block.details["results"]] == ["turn0search0", "turn0search1"]
        # Announced once, on completion, when the query is known.
        assert display.events == [("call", "web_search"), ("result", "web_search")]
        assert any("python 3.12 release notes" in line for line in logger.infos)
        assert session._open_web_searches == {}

    def test_completed_without_started_is_recorded(self):
        blocks = _feed(CodexSession(mcp_servers=[]), [FIND_COMPLETED])
        assert len(blocks) == 1
        assert blocks[0].arguments["action"] == {
            "type": "find_in_page",
            "url": "https://docs.python.org/3/whatsnew/3.12.html",
            "pattern": "PEP",
        }
        assert blocks[0].output.startswith("turn0view0 | ")
        assert blocks[0].output.endswith("| Total lines: 1695")

    def test_empty_results_say_so(self):
        blocks = _feed(CodexSession(mcp_servers=[]), [EMPTY_STARTED, EMPTY_COMPLETED])
        assert blocks[0].output == "(no results)"
        assert blocks[0].details == {"results": []}

    def test_absent_results_say_so(self):
        # The legacy search path omits ``results`` entirely.
        item = json.loads(EMPTY_COMPLETED)
        del item["item"]["results"]
        blocks = _feed(CodexSession(mcp_servers=[]), [json.dumps(item)])
        assert blocks[0].details is None
        assert "no structured results" in blocks[0].output
        assert not blocks[0].is_error

    def test_long_snippets_are_cut_in_the_text_but_kept_in_details(self):
        item = json.loads(SEARCH_COMPLETED)
        item["item"]["results"][0]["snippet"] = "word\n" * 200
        blocks = _feed(CodexSession(mcp_servers=[]), [json.dumps(item)])
        first = blocks[0].output.splitlines()[0]
        assert first.endswith("...")
        assert len(first) < 400
        assert blocks[0].details["results"][0]["snippet"] == "word\n" * 200

    def test_order_is_the_order_searches_started(self):
        session = CodexSession(mcp_servers=[])
        blocks = _feed(session, [SEARCH_STARTED, EMPTY_STARTED, EMPTY_COMPLETED, SEARCH_COMPLETED, AGENT_MESSAGE])
        assert [getattr(b, "id", None) for b in blocks[:2]] == [
            "exec-9aeaf635-51b7-4014-b009-f27c36607e32",
            "exec-58c78d3f-dffd-470c-8b45-1cda260537d5",
        ]

    def test_unhandled_item_types_are_logged_once(self):
        session = CodexSession(mcp_servers=[])
        logger = _Logger()
        session.set_logger(logger)
        todo = {"type": "item.started", "item": {"id": "item_9", "type": "todo_list", "items": []}}
        blocks = []
        for event_type in ("item.started", "item.updated", "item.completed"):
            session._process_event({**todo, "type": event_type}, blocks, {}, None)
        assert blocks == []
        assert len(logger.warnings) == 1
        assert "todo_list" in logger.warnings[0]

    def test_known_item_types_do_not_warn(self):
        session = CodexSession(mcp_servers=[])
        logger = _Logger()
        session.set_logger(logger)
        _feed(session, [SEARCH_STARTED, SEARCH_COMPLETED, AGENT_MESSAGE])
        assert logger.warnings == []


class TestCodexWebSearchEndToEnd:
    """Through ``send`` against a fake CLI, then onto disk and back."""

    def _shim(self, tmp_path, lines: list[str], monkeypatch) -> None:
        fake = tmp_path / "bin" / "codex"
        fake.parent.mkdir()
        payload = "\n".join(lines) + "\n"
        fake.write_text(f"#!{sys.executable}\nimport sys\nsys.stdout.write({payload!r})\nsys.stdout.flush()\n")
        fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
        monkeypatch.setenv("PATH", f"{fake.parent}{os.pathsep}{os.environ['PATH']}")

    def test_a_search_never_completed_is_closed_out_as_an_error(self, tmp_path, monkeypatch):
        self._shim(
            tmp_path,
            [
                '{"type":"thread.started","thread_id":"th-1"}',
                SEARCH_STARTED,
                SEARCH_COMPLETED,
                OPEN_STARTED,  # the request failed: codex sends no completion
                AGENT_MESSAGE,
                TURN_COMPLETED,
            ],
            monkeypatch,
        )
        session = CodexSession(mcp_servers=[], model="gpt-test")
        turn = session.send("search")

        searches = [b for b in turn.output if isinstance(b, ToolUse)]
        assert [b.id for b in searches] == [
            "exec-9aeaf635-51b7-4014-b009-f27c36607e32",
            "exec-771e5b14-1768-46af-85bb-80418454d3a3",
        ]
        done, open_ = searches
        assert not done.is_error
        assert open_.is_error
        assert open_.output == WEB_SEARCH_INCOMPLETE
        assert open_.arguments == {"query": "", "action": {"type": "other"}}
        assert turn.result == "done"

        # The saved trajectory carries both blocks, details included.
        store = SessionStore(tmp_path / "data", session.session_id)
        store.append_turn(turn, session.trajectory, raw_output=session.last_raw_output)
        saved = json.loads((store.session_dir / "trajectory.json").read_text())
        out = saved["turns"][0]["output"]
        assert [b["name"] for b in out if b["type"] == "tool_use"] == ["web_search", "web_search"]
        assert out[0]["details"]["results"][0]["url"] == "https://www.python.org/getit/"
        assert out[1]["is_error"] is True and "details" not in out[1]
        events = [json.loads(line) for line in store.jsonl_path.read_text().splitlines()]
        results = [e for e in events if e["type"] == "tool_result"]
        assert results[0]["details"]["results"][1]["ref_id"] == "turn0search1"

        again = Trajectory.from_dict(saved)
        assert again.turns[0].tool_calls[0].details == done.details
        assert again.turns[0].tool_calls[0].arguments == done.arguments


def test_a_tool_without_details_serialises_as_before():
    turn = Turn(input="x", output=[ToolUse(id="t", name="Bash", arguments={"command": "ls"}, output="a")])
    block = turn.to_dict()["output"][0]
    assert "details" not in block
    assert Turn.from_dict(turn.to_dict()).tool_calls[0].details is None


# -- Claude fixtures ----------------------------------------------------------

WEBSEARCH_USE = {
    "type": "assistant",
    "message": {
        "model": "claude-haiku-5-5",
        "id": "msg_011CgiTuBGrZRC3KsSADv5gi",
        "type": "message",
        "role": "assistant",
        "content": [
            {
                "type": "tool_use",
                "id": "toolu_01JfTcVouFgJSCVeTx3TVrbY",
                "name": "WebSearch",
                "input": {"query": "Python 3.0 release year", "mode": "standard"},
                "caller": {"type": "direct"},
            }
        ],
        "stop_reason": None,
    },
    "parent_tool_use_id": None,
    "wire_tool_inputs": {"toolu_01JfTcVouFgJSCVeTx3TVrbY": {"query": "Python 3.0 release year", "mode": "standard"}},
}
WEBSEARCH_TEXT = (
    'Web search results for query: "Python 3.0 release year"\n\n'
    'Links: [{"title":"Python 3.0.0","url":"https://www.python.org/downloads/release/python-300/"},'
    '{"title":"Python 3.0 Released","url":"https://intertwingly.net/blog/2008/12/04/Python-3-0-Released"}]\n\n'
    "Python 3.0 was released in 2008, specifically on December 3, 2008.\n\n\n"
    "REMINDER: You MUST include the sources above in your response to the user using markdown hyperlinks."
)
WEBSEARCH_RESULT = {
    "type": "user",
    "message": {
        "role": "user",
        "content": [
            {"tool_use_id": "toolu_01JfTcVouFgJSCVeTx3TVrbY", "type": "tool_result", "content": WEBSEARCH_TEXT}
        ],
    },
    "parent_tool_use_id": None,
    "tool_use_result": {
        "query": "Python 3.0 release year",
        "results": [
            {
                "tool_use_id": "srvtoolu_01T4By5Hnh8FHPTPyDcarV9r",
                "content": [
                    {"title": "Python 3.0.0", "url": "https://www.python.org/downloads/release/python-300/"},
                    {
                        "title": "Python 3.0 Released",
                        "url": "https://intertwingly.net/blog/2008/12/04/Python-3-0-Released",
                    },
                ],
            },
            "Python 3.0 was released in 2008, specifically on December 3, 2008.",
        ],
        "durationSeconds": 3.2224360160000005,
        "searchCount": 1,
    },
    "tool_result_meta": [{"id": "toolu_01JfTcVouFgJSCVeTx3TVrbY"}],
}
WEBFETCH_USE = {
    "type": "assistant",
    "message": {
        "model": "claude-haiku-5-5",
        "id": "msg_011CgiTuXLcS4pYdmyPoeyGB",
        "role": "assistant",
        "content": [
            {
                "type": "tool_use",
                "id": "toolu_01JNbHP9bZGgRuvWdeFt6NNr",
                "name": "WebFetch",
                "input": {
                    "url": "https://example.com/",
                    "prompt": "What is the title of this page? Reply with the title only.",
                },
            }
        ],
    },
}
WEBFETCH_RESULT = {
    "type": "user",
    "message": {
        "role": "user",
        "content": [
            {"tool_use_id": "toolu_01JNbHP9bZGgRuvWdeFt6NNr", "type": "tool_result", "content": "Example Domain"}
        ],
    },
    "tool_use_result": {
        "bytes": 577,
        "code": 200,
        "codeText": "OK",
        "result": "Example Domain",
        "durationMs": 845,
        "url": "https://example.com/",
    },
}
READ_USE = {
    "type": "assistant",
    "message": {"content": [{"type": "tool_use", "id": "toolu_read", "name": "Read", "input": {"file_path": "/a"}}]},
}
READ_RESULT = {
    "type": "user",
    "message": {"content": [{"tool_use_id": "toolu_read", "type": "tool_result", "content": "1\tx"}]},
    "tool_use_result": {"type": "text", "file": {"filePath": "/a", "content": "x"}},
}

# The Messages API's server-tool shapes, which Claude Code passes through when
# the main request carries a server tool.
SERVER_SEARCH = {
    "type": "assistant",
    "message": {
        "id": "msg_srv",
        "role": "assistant",
        "content": [
            {
                "type": "server_tool_use",
                "id": "srvtoolu_01WYG3ziw53XMcoyKL4XcZmE",
                "name": "web_search",
                "input": {"query": "claude shannon birth date"},
            },
            {
                "type": "web_search_tool_result",
                "tool_use_id": "srvtoolu_01WYG3ziw53XMcoyKL4XcZmE",
                "content": [
                    {
                        "type": "web_search_result",
                        "url": "https://en.wikipedia.org/wiki/Claude_Shannon",
                        "title": "Claude Shannon - Wikipedia",
                        "encrypted_content": "EqgfCioIARgBIiQ3YTAwMjY1Mi1mZjM5LTQ1NGUtODgxNC1kNjNjNTk1ZWI3Y...",
                        "page_age": "April 30, 2025",
                    }
                ],
            },
            {"type": "text", "text": "Claude Shannon was born on April 30, 1916."},
        ],
    },
}
SERVER_FETCH = {
    "type": "assistant",
    "message": {
        "id": "msg_srv2",
        "role": "assistant",
        "content": [
            {
                "type": "server_tool_use",
                "id": "srvtoolu_fetch",
                "name": "web_fetch",
                "input": {"url": "https://example.com/"},
            }
        ],
    },
}
SERVER_FETCH_RESULT = {
    "type": "assistant",
    "message": {
        "id": "msg_srv2",
        "role": "assistant",
        "content": [
            {
                "type": "web_fetch_tool_result",
                "tool_use_id": "srvtoolu_fetch",
                "content": {
                    "type": "web_fetch_result",
                    "url": "https://example.com/",
                    "content": {
                        "type": "document",
                        "source": {"type": "text", "media_type": "text/plain", "data": "Example Domain\nThis domain"},
                        "title": "Example Domain",
                    },
                    "retrieved_at": "2025-08-25T10:30:00Z",
                },
            }
        ],
    },
}
SERVER_SEARCH_ERROR = {
    "type": "assistant",
    "message": {
        "content": [
            {"type": "server_tool_use", "id": "srvtoolu_err", "name": "web_search", "input": {"query": "q"}},
            {
                "type": "web_search_tool_result",
                "tool_use_id": "srvtoolu_err",
                "content": {"type": "web_search_tool_result_error", "error_code": "max_uses_exceeded"},
            },
        ]
    },
}


class TestClaudeWebTools:
    def _run(self, events, display=None):
        session = ClaudeCodeSession(mcp_servers=[])
        blocks, tool_blocks = [], {}
        for event in events:
            session._process_event(event, blocks, tool_blocks, display)
        return [b for b in blocks if isinstance(b, ToolUse)]

    def test_websearch_and_webfetch_are_recorded_with_their_results(self):
        search, fetch = self._run([WEBSEARCH_USE, WEBSEARCH_RESULT, WEBFETCH_USE, WEBFETCH_RESULT])
        assert search.name == "WebSearch"
        assert search.arguments == {"query": "Python 3.0 release year", "mode": "standard"}
        assert search.output == WEBSEARCH_TEXT
        assert search.details["results"][0]["content"][0]["url"].startswith("https://www.python.org/")
        assert search.details["searchCount"] == 1
        assert fetch.name == "WebFetch"
        assert fetch.arguments["url"] == "https://example.com/"
        assert fetch.output == "Example Domain"
        assert fetch.details["code"] == 200

    def test_other_tools_keep_no_structured_result(self):
        (read,) = self._run([READ_USE, READ_RESULT])
        assert read.output == "1\tx"
        assert read.details is None

    def test_server_side_web_search_is_recorded(self):
        display = _Display()
        (search,) = self._run([SERVER_SEARCH], display=display)
        assert search.id == "srvtoolu_01WYG3ziw53XMcoyKL4XcZmE"
        assert search.name == "web_search"
        assert search.arguments == {"query": "claude shannon birth date"}
        assert (
            search.output
            == "Claude Shannon - Wikipedia | https://en.wikipedia.org/wiki/Claude_Shannon | April 30, 2025"
        )
        assert not search.is_error
        assert search.details["type"] == "web_search_tool_result"
        assert "encrypted_content" not in search.details["content"][0]
        assert display.events == [("call", "web_search"), ("result", "web_search")]

    def test_server_side_web_fetch_paired_across_events(self):
        (fetch,) = self._run([SERVER_FETCH, SERVER_FETCH_RESULT])
        assert fetch.name == "web_fetch"
        assert fetch.output.splitlines()[0] == "https://example.com/ | Example Domain | 2025-08-25T10:30:00Z"
        assert "This domain" in fetch.output
        assert fetch.details["content"]["url"] == "https://example.com/"

    def test_server_side_error_is_an_error(self):
        (search,) = self._run([SERVER_SEARCH_ERROR])
        assert search.is_error
        assert "max_uses_exceeded" in search.output

    def test_end_to_end_into_the_saved_trajectory(self, tmp_path, monkeypatch):
        monkeypatch.setenv("CAW_NATIVE_SUBAGENTS", "0")
        result = {"type": "result", "subtype": "success", "is_error": False, "result": "2008", "usage": {}}
        lines = [WEBSEARCH_USE, WEBSEARCH_RESULT, SERVER_SEARCH, result]
        fake = tmp_path / "bin" / "claude"
        fake.parent.mkdir()
        payload = "".join(json.dumps(e) + "\n" for e in lines)
        fake.write_text(f"#!{sys.executable}\nimport sys\nsys.stdin.read()\nsys.stdout.write({payload!r})\n")
        fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
        monkeypatch.setenv("PATH", f"{fake.parent}{os.pathsep}{os.environ['PATH']}")

        session = ClaudeCodeSession(mcp_servers=[])
        turn = session._send_once("go")
        store = SessionStore(tmp_path / "data", session.session_id)
        store.append_turn(turn, session.trajectory)
        saved = json.loads((store.session_dir / "trajectory.json").read_text())
        tools = [b for b in saved["turns"][0]["output"] if b["type"] == "tool_use"]
        assert [t["name"] for t in tools] == ["WebSearch", "web_search"]
        assert tools[0]["details"]["query"] == "Python 3.0 release year"
        assert tools[1]["output"].startswith("Claude Shannon - Wikipedia")


def _as_session_rows(events):
    """stream-json events as the canonical session JSONL spells them."""
    rows = [{"type": "user", "message": {"role": "user", "content": "go"}, "timestamp": "2026-11-04T00:00:00Z"}]
    for event in events:
        row = dict(event)
        if "tool_use_result" in row:
            row["toolUseResult"] = row.pop("tool_use_result")
        rows.append(row)
    return rows


class TestClaudeSessionJsonl:
    def test_sidechain_transcript_keeps_web_results(self, tmp_path):
        path = tmp_path / "agent-x.jsonl"
        rows = _as_session_rows([WEBSEARCH_USE, WEBSEARCH_RESULT, SERVER_SEARCH])
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        turns, *_ = _parse_transcript(path)
        tools = turns[0].tool_calls
        assert [t.name for t in tools] == ["WebSearch", "web_search"]
        assert tools[0].details["searchCount"] == 1
        assert tools[1].output.startswith("Claude Shannon - Wikipedia")

    def test_claudep_drain_keeps_web_results(self, tmp_path):
        path = tmp_path / "session.jsonl"
        rows = _as_session_rows([WEBFETCH_USE, WEBFETCH_RESULT, SERVER_SEARCH])
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        session = ClaudePSession(mcp_servers=[])
        blocks, tool_blocks = [], {}
        session._drain_jsonl(path, 0, blocks, tool_blocks, None)
        fetch, search = [b for b in blocks if isinstance(b, ToolUse)]
        assert fetch.output == "Example Domain"
        assert fetch.details["url"] == "https://example.com/"
        assert search.name == "web_search"
        assert "wikipedia" in search.output


@pytest.mark.parametrize("raw", [SEARCH_STARTED, SEARCH_COMPLETED, FIND_COMPLETED, EMPTY_COMPLETED])
def test_codex_fixtures_are_valid_json(raw):
    assert json.loads(raw)["item"]["type"] == "web_search"
