"""Tests for turning a codex `turn.completed` usage blob into UsageStats.

Codex reports the whole prompt in `input_tokens`, with `cached_input_tokens`
and `cache_write_input_tokens` as disjoint subsets of it that bill at their own
rates. caw stores the three buckets separately so each is priced correctly.
"""

from __future__ import annotations

from caw.models import UsageStats
from caw.pricing import compute_cost
from caw.providers.codex import CodexSession

MODEL = "gpt-6-astra"


def _usage(**overrides) -> UsageStats:
    blob = {
        "input_tokens": 10_000,
        "cached_input_tokens": 6_000,
        "cache_write_input_tokens": 1_000,
        "output_tokens": 500,
        "reasoning_output_tokens": 400,
    }
    blob.update(overrides)
    session = CodexSession(mcp_servers=[], model=MODEL)
    return session._parse_usage({"type": "turn.completed", "usage": blob})


class TestTokenBuckets:
    def test_cache_writes_are_recorded(self):
        assert _usage().cache_write_tokens == 1_000

    def test_uncached_input_excludes_reads_and_writes(self):
        # 10,000 prompt tokens = 6,000 read from cache + 1,000 written + 3,000 plain.
        assert _usage().input_tokens == 3_000

    def test_buckets_add_back_up_to_the_reported_prompt(self):
        usage = _usage()
        assert usage.input_tokens + usage.cache_read_tokens + usage.cache_write_tokens == 10_000

    def test_reasoning_tokens_are_left_inside_output(self):
        # codex reports `total_tokens = input + output`, so reasoning is already
        # part of output_tokens — adding it again would double-count.
        assert _usage().output_tokens == 500

    def test_missing_cache_fields_default_to_zero(self):
        usage = _usage(cached_input_tokens=0, cache_write_input_tokens=0)
        assert (usage.input_tokens, usage.cache_read_tokens, usage.cache_write_tokens) == (10_000, 0, 0)

    def test_an_absent_usage_blob_is_all_zeros(self):
        session = CodexSession(mcp_servers=[], model=MODEL)
        usage = session._parse_usage({"type": "turn.completed"})
        assert usage.total_tokens == 0
        assert usage.cost_usd == 0.0

    def test_inconsistent_counts_clamp_at_zero(self):
        # Defensive: subsets that somehow exceed the whole must not go negative.
        usage = _usage(cached_input_tokens=9_000, cache_write_input_tokens=9_000)
        assert usage.input_tokens == 0


class TestPricing:
    def test_each_bucket_is_billed_at_its_own_rate(self):
        usage = _usage()

        # gpt-6-astra: $10 input, $1 cached, $12.50 writes, $50 output per 1M.
        expected = (3_000 * 10.0 + 6_000 * 1.0 + 1_000 * 12.5 + 500 * 50.0) / 1_000_000
        assert usage.cost_usd == expected
        assert usage.cost_usd == compute_cost("codex", MODEL, usage)

    def test_cache_writes_are_no_longer_free(self):
        priced = _usage()
        ignored = UsageStats(
            input_tokens=priced.input_tokens,
            output_tokens=priced.output_tokens,
            cache_read_tokens=priced.cache_read_tokens,
        )
        assert priced.cost_usd > compute_cost("codex", MODEL, ignored)

    def test_a_model_without_a_write_rate_bills_them_as_input(self):
        # gpt-5.3-codex predates separately-priced cache writes.
        usage = UsageStats(input_tokens=1_000, cache_write_tokens=1_000)
        plain = UsageStats(input_tokens=2_000)
        assert compute_cost("codex", "gpt-5.3-codex", usage) == compute_cost("codex", "gpt-5.3-codex", plain)
