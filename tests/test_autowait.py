"""Unit tests for the auto-wait-on-usage-limit feature."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest

from caw.models import TextBlock, Turn, UsageLimit
from caw.provider import ProviderSession
from caw.providers.claude_code import (
    _DEFAULT_WAIT_MINUTES,
    ClaudeCodeSession,
    _parse_reset_minutes,
    detect_usage_limit,
    read_usage_limit,
)
from caw.providers.codex import (
    _DEFAULT_WAIT_MINUTES as _CODEX_DEFAULT_WAIT_MINUTES,
    CodexSession,
    _parse_codex_reset_minutes,
    detect_codex_usage_limit,
    read_codex_usage_limit,
)

#: The two limits Claude Code emits, as captured live on one account two days
#: apart. Everything about telling them apart is tested against these strings.
_SESSION_MSG = "You've hit your session limit · resets 4:50pm (UTC)"
_WEEKLY_MSG = "You've hit your weekly limit · resets Sep 17, 11am (UTC)"

#: A fixed clock for the parser tests: a Sunday morning, four days before the
#: weekly reset above and seven hours before the session one.
_NOW = datetime(2026, 9, 13, 10, 0, tzinfo=timezone.utc)


def _limit(minutes: int, **fields) -> UsageLimit:
    """What a provider's typed hook hands the wrapper for a *minutes*-long wait."""
    return UsageLimit(wait_seconds=minutes * 60, **fields)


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
        # The real codex detection, on a mocked transport.
        mock_ps.get_usage_limit.side_effect = CodexSession(mcp_servers=[]).get_usage_limit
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
        mock_ps.get_usage_limit.return_value = _limit(60)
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
        mock_ps.get_usage_limit.side_effect = [_limit(5), None]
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

        limit_turn = Turn(input="hi", output=[TextBlock(text="limit · resets 3am (UTC)")])
        ok_turn = Turn(input=_AUTO_WAIT_RESUME_MESSAGE, output=[TextBlock(text="Done!")])
        mock_ps = MagicMock()
        mock_ps.send.side_effect = [limit_turn, ok_turn]
        mock_ps.get_usage_limit.side_effect = [_limit(wait_minutes), None]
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

        limit_turn = Turn(input="hi", output=[TextBlock(text="limit · resets 3am (UTC)")])
        ok_turn = Turn(input=_AUTO_WAIT_RESUME_MESSAGE, output=[TextBlock(text="Done!")])
        mock_ps = MagicMock()
        mock_ps.send.side_effect = [limit_turn, ok_turn]
        mock_ps.get_usage_limit.side_effect = [_limit(wait_minutes), None]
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


# ---------------------------------------------------------------------------
# read_usage_limit — a weekly limit told apart from a session one
# ---------------------------------------------------------------------------


class TestReadUsageLimit:
    """The two limits Claude Code emits, read on a fixed clock.

    A weekly limit used to fall through to the flat default because the date in
    front of its clock did not match, so a reset four days out was reported as
    a one-hour wait — and auto-wait slept an hour, hit the same wall, and
    repeated, holding its slot the whole time. Every case here is a synthetic
    message against ``_NOW``; nothing spends quota or waits.
    """

    def test_the_session_limit_is_classified_and_parsed(self):
        r = read_usage_limit(_SESSION_MSG, now=_NOW)
        assert r.kind == "session"
        assert r.timing_source == "parsed"
        assert r.resets_at == datetime(2026, 9, 13, 16, 50, tzinfo=timezone.utc)
        assert r.wait_minutes == 6 * 60 + 50 + 5

    @pytest.mark.parametrize(
        "text,hour,minute",
        [
            ("You've hit your session limit · resets 4:50pm (UTC)", 16, 50),
            ("You've hit your session limit · resets 11:50am (UTC)", 11, 50),
            ("You've hit your session limit · resets 12:50am (UTC)", 0, 50),
            ("You've hit your usage limit · resets 3am (UTC)", 3, 0),
        ],
    )
    def test_an_undated_message_waits_exactly_what_the_old_code_produced(self, text, hour, minute):
        """The regression guard on the regex change: making a date optional in
        front of the clock must not move an undated message's wait by a minute.
        The old arithmetic is restated here verbatim, on both sides of the
        next-occurrence rollover."""
        for now in (_NOW, _NOW.replace(hour=23, minute=59)):
            reset = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
            if reset <= now:
                reset += timedelta(days=1)
            legacy = max(1, int((reset - now).total_seconds() / 60) + 5)
            assert read_usage_limit(text, now=now).wait_minutes == legacy

    def test_the_weekly_limit_is_days_out_not_an_hour(self):
        r = read_usage_limit(_WEEKLY_MSG, now=_NOW)
        assert r.kind == "weekly"
        assert r.timing_source == "parsed"
        assert r.resets_at == datetime(2026, 9, 17, 11, 0, tzinfo=timezone.utc)
        assert r.wait_minutes == 4 * 24 * 60 + 60 + 5
        assert r.wait_minutes != _DEFAULT_WAIT_MINUTES, "the bug: a weekly limit reported as the flat default"

    def test_resets_at_carries_no_buffer_and_the_wait_carries_exactly_one(self):
        r = read_usage_limit(_WEEKLY_MSG, now=_NOW)
        unbuffered = (r.resets_at - _NOW).total_seconds() / 60
        assert r.wait_minutes == unbuffered + 5

    def test_a_long_month_name_and_a_named_zone(self):
        r = read_usage_limit("You've hit your weekly limit · resets September 15, 9:30pm (US/Eastern)", now=_NOW)
        assert r.kind == "weekly"
        assert r.timing_source == "parsed"
        assert r.resets_at == datetime(2026, 9, 16, 1, 30, tzinfo=timezone.utc)

    def test_a_december_reading_of_a_january_reset_lands_next_year(self):
        now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
        r = read_usage_limit("You've hit your weekly limit · resets Jan 2, 9am (UTC)", now=now)
        assert r.resets_at == datetime(2027, 1, 2, 9, 0, tzinfo=timezone.utc)
        assert r.wait_minutes == 2 * 24 * 60 + 21 * 60 + 5, "not a wait a year in the past"

    def test_a_dated_reset_is_never_rolled_forward_a_day_but_a_bare_clock_still_is(self):
        """The next-occurrence rule exists because a bare clock time is
        ambiguous; a date is not, and applying both rules would push a correctly
        parsed weekly reset 24 hours out."""
        now = datetime(2026, 9, 13, 12, 0, tzinfo=timezone.utc)
        dated = read_usage_limit("You've hit your weekly limit · resets Sep 13, 9am (UTC)", now=now)
        assert dated.resets_at == datetime(2026, 9, 13, 9, 0, tzinfo=timezone.utc)
        assert dated.wait_minutes == 1, "already past: the floor, not a day's wait"
        bare = read_usage_limit("You've hit your session limit · resets 9am (UTC)", now=now)
        assert bare.resets_at == datetime(2026, 9, 14, 9, 0, tzinfo=timezone.utc)

    def test_a_named_zone_across_a_dst_boundary_on_both_shapes(self):
        """US/Eastern leaves DST at 2am on 1 Nov 2026. The wait is real elapsed
        time, not the wall-clock difference two datetimes in one zone give."""
        # 05:00 UTC is 01:00 EDT; 3am that morning is already EST, i.e. 08:00
        # UTC — three hours away, though the wall clock says two.
        bare = read_usage_limit(
            "You've hit your session limit · resets 3am (US/Eastern)",
            now=datetime(2026, 11, 1, 5, 0, tzinfo=timezone.utc),
        )
        assert bare.resets_at == datetime(2026, 11, 1, 8, 0, tzinfo=timezone.utc)
        assert bare.wait_minutes == 3 * 60 + 5
        # Read on the 30th (EDT), reset on the 3rd (EST): 9am has moved from
        # 13:00 UTC to 14:00 UTC in between.
        dated = read_usage_limit(
            "You've hit your weekly limit · resets Nov 3, 9am (US/Eastern)",
            now=datetime(2026, 10, 30, 12, 0, tzinfo=timezone.utc),
        )
        assert dated.resets_at == datetime(2026, 11, 3, 14, 0, tzinfo=timezone.utc)
        assert dated.wait_minutes == 4 * 24 * 60 + 2 * 60 + 5

    @pytest.mark.parametrize(
        "text",
        [
            "You've hit your weekly limit · resets Sep 17, 11am (Mars/Olympus)",  # unknown zone
            "You've hit your weekly limit · resets Sep 17, 13pm (UTC)",  # malformed clock
            "You've hit your weekly limit · resets Foo 17, 11am (UTC)",  # not a month
            "You've hit your weekly limit · resets Sep 32, 11am (UTC)",  # day out of range
            "You've hit your weekly limit · resets Feb 30, 11am (UTC)",
            "You've hit your weekly limit and it resets sometime soon",  # no clock at all
        ],
    )
    def test_unreadable_timing_keeps_the_limit_and_the_kind(self, text):
        r = read_usage_limit(text, now=_NOW)
        assert r is not None, "a confirmed limit must never be erased by a timing it cannot read"
        assert r.kind == "weekly", "the kind is read off the phrase and is usable on its own"
        assert r.timing_source == "estimated"
        assert r.resets_at is None
        assert r.wait_minutes == _DEFAULT_WAIT_MINUTES

    def test_detection_width_is_unchanged(self):
        """A limit phrase with no ``resets`` clause is still not a limit — this
        plan classifies, it does not widen what counts."""
        assert read_usage_limit("You've hit your weekly limit.", now=_NOW) is None
        assert read_usage_limit("You've hit your session limit.", now=_NOW) is None
        assert read_usage_limit("The timer resets at 3am.", now=_NOW) is None

    def test_unrecognised_phrasing_is_unknown_and_never_inferred_from_the_duration(self):
        # A four-day wait that never says "weekly" ...
        long = read_usage_limit("You've hit your usage limit · resets Sep 17, 11am (UTC)", now=_NOW)
        assert long.kind == "unknown"
        assert long.wait_minutes > 24 * 60
        # ... and a two-hour wait that does. The ranges overlap; only the phrase can tell.
        short = read_usage_limit("You've hit your weekly limit · resets 12pm (UTC)", now=_NOW)
        assert short.kind == "weekly"
        assert short.wait_minutes < 3 * 60

    def test_the_integer_face_agrees_with_the_reading(self):
        for text in (_SESSION_MSG, _WEEKLY_MSG, "limit · resets 3am (Mars/Olympus)"):
            assert detect_usage_limit(text) == read_usage_limit(text).wait_minutes
        assert detect_usage_limit("no limit here") is None


# ---------------------------------------------------------------------------
# The typed hook on provider sessions
# ---------------------------------------------------------------------------


class TestGetUsageLimit:
    """``get_usage_limit`` is what the wrapper acts on; ``detect_usage_limit``
    stays for callers that want minutes and for providers that never learned
    the typed hook."""

    def test_the_claude_session_hands_over_the_reading_with_provider_and_raw(self):
        session = ClaudeCodeSession(mcp_servers=[])
        limit = session.get_usage_limit(Turn(input="hi", output=[TextBlock(text=_WEEKLY_MSG)]))
        assert limit.kind == "weekly"
        assert limit.timing_source == "parsed"
        assert limit.provider == "claude_code"
        assert limit.raw == _WEEKLY_MSG
        assert limit.resets_at.endswith("-09-17T11:00:00+00:00")
        assert limit.retry_at == "", "resolving the wait against the clock is the wrapper's job"
        assert session.get_usage_limit(Turn(input="hi", output=[TextBlock(text="hello")])) is None

    def test_claudep_reads_the_terminal_when_the_turn_says_nothing(self):
        from caw.providers.claudep import ClaudePSession

        session = ClaudePSession(mcp_servers=[])
        session._last_raw_output = "\x1b[31m" + _WEEKLY_MSG + "\x1b[0m"
        turn = Turn(input="hi", output=[])
        limit = session.get_usage_limit(turn)
        assert limit is not None
        assert limit.kind == "weekly"
        assert limit.provider == "claudep"
        assert limit.raw == _WEEKLY_MSG, "the cleaned terminal, which is where the TUI put it"
        assert session.detect_usage_limit(turn) == limit.wait_seconds // 60

    def test_a_provider_that_overrides_only_the_integer_hook_still_works(self):
        class Legacy(ProviderSession):
            def send(self, message):
                raise NotImplementedError

            def end(self):
                raise NotImplementedError

            @property
            def trajectory(self):
                raise NotImplementedError

            def detect_usage_limit(self, turn):
                return 90 if turn.result == "limited" else None

        legacy = Legacy()
        limit = legacy.get_usage_limit(Turn(input="hi", output=[TextBlock(text="limited")]))
        assert limit == UsageLimit(wait_seconds=90 * 60, kind="unknown", timing_source="estimated", resets_at="")
        assert legacy.get_usage_limit(Turn(input="hi", output=[TextBlock(text="fine")])) is None

    def test_codex_reports_an_unknown_kind_and_honest_timing(self):
        """Codex's wording does not say which quota ran out, so it says so —
        but whether it read a clock or fell back to the default is not guessed."""
        msg = "You've hit your usage limit. Visit https://chatgpt.com/codex/settings/usage or try again at 3:47 PM."
        now = datetime(2026, 9, 13, 10, 0, tzinfo=timezone.utc)
        parsed = read_codex_usage_limit(msg, now=now)
        assert parsed.kind == "unknown"
        assert parsed.timing_source == "parsed"
        assert parsed.resets_at is not None
        assert parsed.wait_minutes == int((parsed.resets_at - now).total_seconds() / 60) + 5

        estimated = read_codex_usage_limit("You've hit your usage limit. Please wait.")
        assert estimated.kind == "unknown"
        assert estimated.timing_source == "estimated"
        assert estimated.resets_at is None
        assert estimated.wait_minutes == _CODEX_DEFAULT_WAIT_MINUTES

        limit = CodexSession(mcp_servers=[]).get_usage_limit(Turn(input="hi", output=[TextBlock(text=msg)]))
        assert limit.provider == "codex"
        assert limit.kind == "unknown"
        assert limit.timing_source == "parsed"


# ---------------------------------------------------------------------------
# The wrapper: what a weekly limit looks like from the embedder's side
# ---------------------------------------------------------------------------

#: A four-day weekly limit, as the Claude provider hands it to the wrapper.
_WEEKLY_LIMIT = UsageLimit(
    wait_seconds=4 * 24 * 3600,
    provider="claude_code",
    raw=_WEEKLY_MSG,
    kind="weekly",
    timing_source="parsed",
    resets_at="2026-09-17T11:00:00+00:00",
)


class TestWeeklyLimitInTheWrapper:
    """Once a weekly limit is timed honestly, the wrapper has to carry the kind
    to the embedder, stop pretending a four-day wait is an hour, and not wake
    five thousand times while it sleeps one out."""

    @staticmethod
    def _session_with(limit: UsageLimit, **kwargs):
        from caw.agent import Session, _AUTO_WAIT_RESUME_MESSAGE

        limit_turn = Turn(input="hi", output=[TextBlock(text=limit.raw)])
        ok_turn = Turn(input=_AUTO_WAIT_RESUME_MESSAGE, output=[TextBlock(text="Done!")])
        mock_ps = MagicMock()
        mock_ps.send.side_effect = [limit_turn, ok_turn]
        mock_ps.get_usage_limit.side_effect = [limit, None]
        mock_ps.last_raw_output = ""
        mock_ps.trajectory = MagicMock()
        return Session(mock_ps, auto_wait=True, **kwargs), limit_turn, ok_turn

    @patch("caw.agent.time.sleep")
    def test_on_usage_limit_receives_the_kind_on_detection_and_on_every_tick(self, mock_sleep):
        seen = []
        session, _, ok_turn = self._session_with(_WEEKLY_LIMIT, on_usage_limit=lambda lim, rem: seen.append((lim, rem)))
        assert session.send("hi") is ok_turn
        assert len(seen) > 1
        assert all(lim.kind == "weekly" for lim, _ in seen)
        assert all(lim.timing_source == "parsed" for lim, _ in seen)
        assert all(lim.resets_at == "2026-09-17T11:00:00+00:00" for lim, _ in seen)
        assert all(lim.retry_at for lim, _ in seen), "resolved against the clock before anyone sees it"
        assert seen[0][1] == 4 * 24 * 3600

    @patch("caw.agent.time.sleep")
    def test_a_cap_below_a_weekly_wait_raises_with_the_kind_and_nothing_sleeps(self, mock_sleep):
        """The behaviour change this fix ships: a caller with a cap used to
        silently sleep an hour on a weekly limit. Now the cap does its job."""
        from caw.agent import UsageWaitTooLong

        session, limit_turn, _ = self._session_with(_WEEKLY_LIMIT, max_usage_wait=6 * 3600)
        with pytest.raises(UsageWaitTooLong) as exc:
            session.send("hi")
        mock_sleep.assert_not_called()
        assert exc.value.limit.kind == "weekly"
        assert exc.value.limit is limit_turn.usage_limit, "the handler gets the same record the turn carries"
        assert "weekly limit" in str(exc.value)

    @patch("caw.agent.time.sleep")
    def test_with_no_cap_the_whole_wait_is_slept_in_scaled_slices(self, mock_sleep):
        session, _, ok_turn = self._session_with(_WEEKLY_LIMIT)
        assert session.send("hi") is ok_turn
        naps = [c.args[0] for c in mock_sleep.call_args_list]
        assert sum(naps) == 4 * 24 * 3600
        assert max(naps) <= 900, "never silent for more than a quarter hour"
        assert len(naps) < 1000, "a four-day wait must not wake ~5,760 times to log a line"

    def test_the_tick_scales_with_the_wait(self):
        from caw.agent import _auto_wait_tick

        assert _auto_wait_tick(5 * 60) == 60, "minutes: every minute, as before"
        assert _auto_wait_tick(4 * 3600) == 72, "hours: about two hundred reports"
        assert _auto_wait_tick(4 * 24 * 3600) == 900, "days: capped at a quarter hour"

    @patch("caw.agent.time.sleep")
    def test_the_limited_turn_is_persisted_before_sleeping(self, mock_sleep):
        order = []
        mock_sleep.side_effect = lambda _s: order.append("sleep")
        store = MagicMock()
        store.append_turn.side_effect = lambda turn, _traj, raw_output=None: order.append(
            ("persist", turn.usage_limit.kind if turn.usage_limit else None)
        )
        session, _, ok_turn = self._session_with(_WEEKLY_LIMIT, store=store)
        assert session.send("hi") is ok_turn
        assert order[0] == ("persist", "weekly"), "another process must be able to read why the slot is idle"
        assert "sleep" in order

    @patch("caw.agent.time.sleep")
    def test_the_log_line_names_the_kind_and_flags_a_guess(self, mock_sleep, caplog):
        with caplog.at_level(logging.WARNING, logger="caw.agent"):
            session, _, _ = self._session_with(_WEEKLY_LIMIT)
            session.send("hi")
        assert "(weekly limit)" in caplog.text
        assert "estimated" not in caplog.text

        caplog.clear()
        guessed = UsageLimit(wait_seconds=3600, raw="weekly limit · resets soon", kind="weekly")
        with caplog.at_level(logging.WARNING, logger="caw.agent"):
            session, _, _ = self._session_with(guessed)
            session.send("hi")
        assert "(weekly limit, timing estimated)" in caplog.text

    def test_the_real_reading_arrives_on_the_turn_with_retry_at_resolved(self):
        """End to end through the real Claude detection, with auto-wait off so
        nothing sleeps: the provider's fields survive the trip and the wrapper
        adds ``retry_at`` — the wait resolved against now, which lands the
        buffer past ``resets_at``."""
        from caw.agent import Session

        limit_turn = Turn(input="hi", output=[TextBlock(text=_SESSION_MSG)])
        mock_ps = MagicMock()
        mock_ps.send.return_value = limit_turn
        mock_ps.get_usage_limit.side_effect = ClaudeCodeSession(mcp_servers=[]).get_usage_limit
        mock_ps.last_raw_output = ""
        mock_ps.trajectory = MagicMock()

        limit = Session(mock_ps, auto_wait=False).send("hi").usage_limit
        assert limit.kind == "session"
        assert limit.timing_source == "parsed"
        assert limit.provider == "claude_code"
        assert limit.raw == _SESSION_MSG
        assert limit.resets_at.endswith("T16:50:00+00:00")
        gap = datetime.fromisoformat(limit.retry_at) - datetime.fromisoformat(limit.resets_at)
        assert timedelta(minutes=4) < gap <= timedelta(minutes=5, seconds=1)
