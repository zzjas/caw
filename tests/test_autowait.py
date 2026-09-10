"""Unit tests for the auto-wait-on-usage-limit feature."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from caw.providers.claude_code import (
    _DEFAULT_WAIT_MINUTES,
    _parse_reset_minutes,
    detect_usage_limit,
)
from caw.providers.codex import (
    _DEFAULT_WAIT_MINUTES as _CODEX_DEFAULT_WAIT_MINUTES,
    _parse_codex_reset_minutes,
    detect_codex_usage_limit,
)


# ---------------------------------------------------------------------------
# detect_usage_limit (free function in claude_code provider)
# ---------------------------------------------------------------------------


class TestDetectUsageLimit:
    """Tests for the Claude Code detection function."""

    def test_no_limit(self):
        assert detect_usage_limit("Here is your answer.") is None

    def test_missing_resets(self):
        assert detect_usage_limit("You've hit your limit.") is None

    def test_missing_limit(self):
        assert detect_usage_limit("The timer resets at 3am.") is None

    def test_simple_limit_message(self):
        text = "You've hit your usage limit · resets 3am (UTC)"
        result = detect_usage_limit(text)
        assert result is not None
        assert isinstance(result, int)
        assert result >= 1

    def test_out_of_extra_usage_message(self):
        text = "You're out of extra usage · resets 9pm (America/Chicago)"
        result = detect_usage_limit(text)
        assert result is not None
        assert isinstance(result, int)
        assert result >= 1

    def test_limit_with_unparseable_time_returns_default(self):
        # Contains both keywords but no parseable reset time
        text = "You've hit your limit and it resets sometime soon"
        result = detect_usage_limit(text)
        assert result == _DEFAULT_WAIT_MINUTES


# ---------------------------------------------------------------------------
# _parse_reset_minutes
# ---------------------------------------------------------------------------


class TestParseResetMinutes:
    """Tests for the reset-time parser."""

    def test_no_match(self):
        assert _parse_reset_minutes("No reset info here") is None

    def test_utc_am(self):
        text = "resets 3am (UTC)"
        result = _parse_reset_minutes(text)
        assert result is not None
        assert result >= 1

    def test_utc_pm(self):
        text = "resets 3pm (UTC)"
        result = _parse_reset_minutes(text)
        assert result is not None
        assert result >= 1

    def test_with_minutes(self):
        text = "resets 3:30am (UTC)"
        result = _parse_reset_minutes(text)
        assert result is not None
        assert result >= 1

    def test_12am(self):
        text = "resets 12am (UTC)"
        result = _parse_reset_minutes(text)
        assert result is not None
        assert result >= 1

    def test_12pm(self):
        text = "resets 12pm (UTC)"
        result = _parse_reset_minutes(text)
        assert result is not None
        assert result >= 1

    def test_unknown_timezone_returns_none(self):
        text = "resets 3am (Mars/Olympus)"
        result = _parse_reset_minutes(text)
        assert result is None

    def test_includes_buffer(self):
        """The returned minutes should include a 5-minute safety buffer."""
        from datetime import datetime, timedelta, timezone

        text = "resets 3am (UTC)"
        result = _parse_reset_minutes(text)
        assert result is not None

        now = datetime.now(timezone.utc)
        reset = now.replace(hour=3, minute=0, second=0, microsecond=0)
        if reset <= now:
            reset += timedelta(days=1)
        raw_minutes = int((reset - now).total_seconds() / 60)

        assert result == raw_minutes + 5


# ---------------------------------------------------------------------------
# CAW_AUTOWAIT env var handling
# ---------------------------------------------------------------------------


class TestAutoWaitEnvVar:
    """Tests for CAW_AUTOWAIT environment variable resolution."""

    def test_default_is_auto_wait_on(self):
        from caw import Agent

        agent = Agent()
        # auto_wait should not be explicitly set to False in kwargs
        assert agent._kwargs.get("auto_wait") is not False

    @pytest.mark.parametrize("env_val", ["0", "false", "False", "no", "off"])
    def test_env_disables_auto_wait(self, monkeypatch, env_val):
        from caw import Agent

        monkeypatch.setenv("CAW_AUTOWAIT", env_val)
        agent = Agent()
        assert agent._kwargs["auto_wait"] is False

    @pytest.mark.parametrize("env_val", ["1", "true", "yes", ""])
    def test_env_does_not_disable_auto_wait(self, monkeypatch, env_val):
        from caw import Agent

        monkeypatch.setenv("CAW_AUTOWAIT", env_val)
        agent = Agent()
        assert agent._kwargs.get("auto_wait") is not False


# ---------------------------------------------------------------------------
# ProviderSession.detect_usage_limit default
# ---------------------------------------------------------------------------


class TestProviderSessionDefault:
    """The base ProviderSession.detect_usage_limit returns None."""

    def test_default_returns_none(self):
        from caw.models import TextBlock, Turn
        from caw.providers.claude_code import ClaudeCodeSession

        # A non-limit turn should return None
        session = ClaudeCodeSession(mcp_servers=[])
        turn = Turn(input="hi", output=[TextBlock(text="hello")])
        assert session.detect_usage_limit(turn) is None

    def test_detects_limit(self):
        from caw.models import TextBlock, Turn
        from caw.providers.claude_code import ClaudeCodeSession

        session = ClaudeCodeSession(mcp_servers=[])
        turn = Turn(
            input="hi",
            output=[TextBlock(text="You've hit your usage limit · resets 3am (UTC)")],
        )
        result = session.detect_usage_limit(turn)
        assert result is not None
        assert result >= 1


# ---------------------------------------------------------------------------
# Core Session auto-wait loop
# ---------------------------------------------------------------------------


class TestCoreSessionAutoWait:
    """Tests that the core Session.send() drives the wait loop."""

    @patch("caw.agent.time.sleep")
    def test_codex_auto_wait_sleeps_and_retries(self, mock_sleep):
        """Codex usage-limit turns trigger the same auto-wait loop."""
        from caw.agent import Session, _AUTO_WAIT_RESUME_MESSAGE
        from caw.models import TextBlock, Turn

        limit_turn = Turn(
            input="hi",
            output=[
                TextBlock(
                    text="You've hit your usage limit. Visit https://chatgpt.com/codex/settings/usage to purchase more credits or try again at 3:47 PM."
                )
            ],
        )
        ok_turn = Turn(input=_AUTO_WAIT_RESUME_MESSAGE, output=[TextBlock(text="Done!")])

        mock_ps = MagicMock()
        mock_ps.send.side_effect = [limit_turn, ok_turn]
        # Simulate CodexSession.detect_usage_limit behaviour
        mock_ps.detect_usage_limit.side_effect = lambda t: detect_codex_usage_limit(t.result)
        mock_ps.last_raw_output = ""
        mock_ps.trajectory = MagicMock()

        session = Session(mock_ps, auto_wait=True)
        result = session.send("hi")

        assert result is ok_turn
        assert mock_sleep.call_count >= 1
        assert mock_ps.send.call_count == 2

    def test_session_auto_wait_true_by_default(self):
        from caw.agent import Session

        mock_ps = MagicMock()
        session = Session(mock_ps)
        assert session._auto_wait is True

    def test_session_auto_wait_false(self):
        from caw.agent import Session

        mock_ps = MagicMock()
        session = Session(mock_ps, auto_wait=False)
        assert session._auto_wait is False

    @patch("caw.agent.time.sleep")
    def test_auto_wait_off_still_records_the_limit(self, mock_sleep):
        """auto_wait=False must not wait — but it still reports WHY it stopped.

        Detection runs either way. A caller that handles limits its own way
        (another account, a re-queue) needs the reset time as data; leaving it to
        re-parse the provider's prose is what makes every embedder import a
        provider module.
        """
        from caw.agent import Session
        from caw.models import TextBlock, Turn

        limit_turn = Turn(
            input="hi",
            output=[TextBlock(text="You've hit your limit · resets 3am (UTC)")],
        )

        mock_ps = MagicMock()
        mock_ps.send.return_value = limit_turn
        mock_ps.detect_usage_limit.return_value = 60
        mock_ps.last_raw_output = ""
        mock_ps.trajectory = MagicMock()

        session = Session(mock_ps, auto_wait=False)
        result = session.send("hi")

        assert result is limit_turn
        mock_sleep.assert_not_called()
        assert result.usage_limit is not None
        assert result.usage_limit.wait_seconds == 60 * 60
        assert result.usage_limit.retry_at

    @patch("caw.agent.time.sleep")
    def test_auto_wait_sleeps_and_retries(self, mock_sleep):
        """When auto_wait=True and provider detects a limit, Session sleeps and retries."""
        from caw.agent import Session, _AUTO_WAIT_RESUME_MESSAGE
        from caw.models import TextBlock, Turn

        limit_turn = Turn(
            input="hi",
            output=[TextBlock(text="You've hit your limit · resets 3am (UTC)")],
        )
        ok_turn = Turn(input=_AUTO_WAIT_RESUME_MESSAGE, output=[TextBlock(text="Done!")])

        mock_ps = MagicMock()
        mock_ps.send.side_effect = [limit_turn, ok_turn]
        mock_ps.detect_usage_limit.side_effect = [5, None]
        mock_ps.last_raw_output = ""
        mock_ps.trajectory = MagicMock()

        session = Session(mock_ps, auto_wait=True)
        result = session.send("hi")

        assert result is ok_turn
        # Slept in slices, totalling the requested wait.
        assert sum(c.args[0] for c in mock_sleep.call_args_list) == 5 * 60
        assert all(c.args[0] <= 60 for c in mock_sleep.call_args_list)
        assert mock_ps.send.call_count == 2
        assert mock_ps.send.call_args_list[1][0][0] == _AUTO_WAIT_RESUME_MESSAGE


# ---------------------------------------------------------------------------
# Codex usage-limit detection
# ---------------------------------------------------------------------------


class TestDetectCodexUsageLimit:
    """Tests for the Codex detection function."""

    def test_no_limit(self):
        assert detect_codex_usage_limit("Here is your answer.") is None

    def test_missing_usage_limit_phrase(self):
        assert detect_codex_usage_limit("try again at 3:47 PM") is None

    def test_simple_limit_message(self):
        text = (
            "You've hit your usage limit. Visit https://chatgpt.com/codex/settings/usage "
            "to purchase more credits or try again at 3:47 PM."
        )
        result = detect_codex_usage_limit(text)
        assert result is not None
        assert isinstance(result, int)
        assert result >= 1

    def test_limit_without_time_returns_default(self):
        text = "You've hit your usage limit. Please wait."
        result = detect_codex_usage_limit(text)
        assert result == _CODEX_DEFAULT_WAIT_MINUTES


class TestParseCodexResetMinutes:
    """Tests for the Codex reset-time parser."""

    def test_no_match(self):
        assert _parse_codex_reset_minutes("No reset info here") is None

    def test_pm_time(self):
        text = "try again at 3:47 PM"
        result = _parse_codex_reset_minutes(text)
        assert result is not None
        assert result >= 1

    def test_am_time(self):
        text = "try again at 6:00 AM"
        result = _parse_codex_reset_minutes(text)
        assert result is not None
        assert result >= 1

    def test_12pm(self):
        text = "try again at 12:00 PM"
        result = _parse_codex_reset_minutes(text)
        assert result is not None
        assert result >= 1

    def test_12am(self):
        text = "try again at 12:00 AM"
        result = _parse_codex_reset_minutes(text)
        assert result is not None
        assert result >= 1

    def test_includes_buffer(self):
        """The returned minutes should include a 5-minute safety buffer."""
        from datetime import datetime, timedelta

        text = "try again at 3:47 PM"
        result = _parse_codex_reset_minutes(text)
        assert result is not None

        now = datetime.now()
        reset = now.replace(hour=15, minute=47, second=0, microsecond=0)
        if reset <= now:
            reset += timedelta(days=1)
        raw_minutes = int((reset - now).total_seconds() / 60)

        assert result == raw_minutes + 5


class TestCodexSessionDetectUsageLimit:
    """Tests for CodexSession.detect_usage_limit override."""

    def test_returns_none_for_normal_turn(self):
        from caw.models import TextBlock, Turn
        from caw.providers.codex import CodexSession

        session = CodexSession(mcp_servers=[])
        turn = Turn(input="hi", output=[TextBlock(text="hello")])
        assert session.detect_usage_limit(turn) is None

    def test_detects_limit(self):
        from caw.models import TextBlock, Turn
        from caw.providers.codex import CodexSession

        session = CodexSession(mcp_servers=[])
        turn = Turn(
            input="hi",
            output=[
                TextBlock(
                    text="You've hit your usage limit. Visit https://chatgpt.com/codex/settings/usage to purchase more credits or try again at 3:47 PM."
                )
            ],
        )
        result = session.detect_usage_limit(turn)
        assert result is not None
        assert result >= 1


# ---------------------------------------------------------------------------
# The usage-limit observer, and the cap
# ---------------------------------------------------------------------------


class TestUsageLimitObserver:
    """``on_usage_limit`` exists so an account-wide limit can be acted on WHILE
    the wait runs, not after the process ends. Everything here is about that
    timing: an embedder running many sessions against one subscription has to
    stop sending work there at detection, and a return value arriving hours later
    is no use for it."""

    @staticmethod
    def _limited_session(wait_minutes=5, **kwargs):
        from caw.agent import Session, _AUTO_WAIT_RESUME_MESSAGE
        from caw.models import TextBlock, Turn

        limit_turn = Turn(input="hi", output=[TextBlock(text="limit · resets 3am (UTC)")])
        ok_turn = Turn(input=_AUTO_WAIT_RESUME_MESSAGE, output=[TextBlock(text="Done!")])
        mock_ps = MagicMock()
        mock_ps.send.side_effect = [limit_turn, ok_turn]
        mock_ps.detect_usage_limit.side_effect = [wait_minutes, None]
        mock_ps.last_raw_output = ""
        mock_ps.trajectory = MagicMock()
        mock_ps._AGENT_NAME = "claude_code"
        return Session(mock_ps, auto_wait=True, **kwargs), ok_turn

    @patch("caw.agent.time.sleep")
    def test_the_handler_fires_before_the_first_sleep(self, mock_sleep):
        calls = []
        order = []
        mock_sleep.side_effect = lambda _s: order.append("sleep")

        def handler(limit, remaining):
            order.append("notify")
            calls.append((limit, remaining))

        session, ok_turn = self._limited_session(on_usage_limit=handler)
        assert session.send("hi") is ok_turn
        assert order[0] == "notify", "an embedder must learn of the limit before we start waiting"
        assert calls[0][1] == 5 * 60, "the first call carries the whole wait"
        assert calls[0][0].provider == "claude_code"
        assert calls[0][0].retry_at

    @patch("caw.agent.time.sleep")
    def test_the_handler_fires_again_as_the_wait_runs_down(self, mock_sleep):
        seen = []
        session, _ = self._limited_session(wait_minutes=5, on_usage_limit=lambda _l, r: seen.append(r))
        session.send("hi")
        assert len(seen) > 1, "a silent multi-hour wait is indistinguishable from a hang"
        assert seen == sorted(seen, reverse=True), "remaining seconds only go down"
        assert seen[-1] > 0, "the last report is still a wait; 0 would mean it is over"

    @patch("caw.agent.time.sleep")
    def test_a_raising_handler_does_not_lose_the_session(self, mock_sleep):
        def handler(_limit, _remaining):
            raise RuntimeError("embedder's redis is down")

        session, ok_turn = self._limited_session(on_usage_limit=handler)
        assert session.send("hi") is ok_turn, "the wait must survive a broken handler"

    @patch("caw.agent.time.sleep")
    def test_no_handler_is_fine(self, mock_sleep):
        session, ok_turn = self._limited_session()
        assert session.send("hi") is ok_turn


class TestUsageWaitCap:
    """``max_usage_wait`` hands the decision back rather than parking a container
    for a reset that was misread."""

    @staticmethod
    def _session(wait_minutes, **kwargs):
        """One limited turn, then a clean one.

        The recovery turn is not optional: a detector that reports a limit on
        EVERY turn makes the auto-wait loop spin forever once the sleep is
        mocked, which is a broken fixture rather than a test of anything.
        """
        from caw.agent import Session, _AUTO_WAIT_RESUME_MESSAGE
        from caw.models import TextBlock, Turn

        limit_turn = Turn(input="hi", output=[TextBlock(text="limit · resets 3am (UTC)")])
        ok_turn = Turn(input=_AUTO_WAIT_RESUME_MESSAGE, output=[TextBlock(text="Done!")])
        mock_ps = MagicMock()
        mock_ps.send.side_effect = [limit_turn, ok_turn]
        mock_ps.detect_usage_limit.side_effect = [wait_minutes, None]
        mock_ps.last_raw_output = ""
        mock_ps.trajectory = MagicMock()
        return Session(mock_ps, auto_wait=True, **kwargs)

    @patch("caw.agent.time.sleep")
    def test_a_wait_over_the_cap_raises_instead_of_sleeping(self, mock_sleep):
        from caw.agent import UsageWaitTooLong

        session = self._session(600, max_usage_wait=3600)
        with pytest.raises(UsageWaitTooLong) as exc:
            session.send("hi")
        mock_sleep.assert_not_called()
        assert exc.value.limit.wait_seconds == 600 * 60
        assert exc.value.cap_seconds == 3600

    @patch("caw.agent.time.sleep")
    def test_the_handler_still_hears_about_a_capped_wait(self, mock_sleep):
        from caw.agent import UsageWaitTooLong

        seen = []
        session = self._session(600, max_usage_wait=60, on_usage_limit=lambda limit, _r: seen.append(limit))
        with pytest.raises(UsageWaitTooLong):
            session.send("hi")
        assert len(seen) == 1, "the account is limited whether or not WE choose to wait on it"

    @patch("caw.agent.time.sleep")
    def test_a_wait_inside_the_cap_is_unaffected(self, mock_sleep):
        session = self._session(5, max_usage_wait=3600)
        session.send("hi")
        assert sum(c.args[0] for c in mock_sleep.call_args_list) == 5 * 60

    def test_no_cap_by_default(self, monkeypatch):
        from caw.agent import Session

        monkeypatch.delenv("CAW_MAX_USAGE_WAIT", raising=False)
        assert Session(MagicMock())._max_usage_wait is None

    @pytest.mark.parametrize(
        "raw,expected",
        [("7200", 7200), ("", None), ("nonsense", None), ("0", None), ("-5", None)],
    )
    def test_the_cap_reads_from_the_environment(self, monkeypatch, raw, expected):
        """A typo must read as "no cap", never as "never wait"."""
        from caw.agent import _env_max_usage_wait

        if raw:
            monkeypatch.setenv("CAW_MAX_USAGE_WAIT", raw)
        else:
            monkeypatch.delenv("CAW_MAX_USAGE_WAIT", raising=False)
        assert _env_max_usage_wait() == expected


class TestUsageLimitOnTheRecord:
    """The limit is data on the turn, and survives a round trip to disk."""

    def test_a_clean_turn_serialises_exactly_as_before(self):
        from caw.models import TextBlock, Turn

        turn = Turn(input="hi", output=[TextBlock(text="ok")])
        assert "usage_limit" not in turn.to_dict()

    def test_a_limit_round_trips(self):
        from caw.models import TextBlock, Turn, UsageLimit

        turn = Turn(
            input="hi",
            output=[TextBlock(text="ok")],
            usage_limit=UsageLimit(wait_seconds=300, retry_at="2026-01-01T00:00:00+00:00", provider="claude_code"),
        )
        back = Turn.from_dict(turn.to_dict())
        assert back.usage_limit == turn.usage_limit

    def test_a_trajectory_lists_every_limit_it_hit(self):
        from caw.models import Trajectory, Turn, UsageLimit

        traj = Trajectory(
            agent="claude_code",
            turns=[
                Turn(input="a", usage_limit=UsageLimit(wait_seconds=60)),
                Turn(input="b"),
                Turn(input="c", usage_limit=UsageLimit(wait_seconds=120)),
            ],
        )
        assert [limit.wait_seconds for limit in traj.usage_limits] == [60, 120]
        assert traj.usage_limited is False, "hitting a limit mid-run is not ending against one"
