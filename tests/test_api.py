import json

import pytest

from ttransfer.api import ApiClient, ModelUnavailable
from ttransfer.budget import Budget, BudgetExceeded, PricesMissing, load_prices, prompt_tokens_upper
from ttransfer.generation import main_job, plan_generation
from ttransfer.pipeline import api_stage
from ttransfer.synthetic import MockTransport


def test_retry_attempts_are_all_logged(ctx, run_api):
    q = ctx.questions()["nq_open"][0]
    t = MockTransport(ctx.questions(), fail_statuses=[500, 429])
    run_api("generate", transport=t, questions=[q])
    att = sorted((r for r in ctx.stores.attempts.records() if r["stage"] != "model_check"), key=lambda r: r["timestamp"])
    first = [r for r in att if r["cache_key"] == main_job(ctx.cfg, ctx.prompts, q).key]
    assert [r["attempt"] for r in first] == [1, 2, 3]
    assert [r["status"] for r in first] == [500, 429, 200]
    assert [r["outcome"] for r in first] == ["failure", "failure", "success"]
    for r in att:
        for f in ("timestamp", "request_params", "request_id", "raw_response", "usage", "system_fingerprint", "status", "attempt"):
            assert f in r
    assert first[0]["usage"] is None and first[0]["system_fingerprint"] is None
    assert first[2]["usage"]["prompt_tokens"] > 0 and first[2]["system_fingerprint"] == "fp_synthetic"
    assert ctx.stores.main.get(first[0]["cache_key"])["attempts"] == 3


def test_exhausted_retries_record_request_failure_and_are_retried_later(ctx, run_api):
    q = ctx.questions()["nq_open"][0]
    t = MockTransport(ctx.questions(), fail_statuses=[503] * 4)
    run_api("generate", transport=t, questions=[q])
    key = main_job(ctx.cfg, ctx.prompts, q).key
    assert ctx.stores.main.get(key)["status"] == "request_failure"
    assert len(plan_generation(ctx.cfg, ctx.prompts, ctx.stores, [q])) == 1
    run_api("generate", questions=[q])
    assert ctx.stores.main.get(key)["status"] in ("answered", "abstained")


def test_non_retryable_error_is_not_retried(ctx, run_api):
    q = ctx.questions()["nq_open"][0]
    t = MockTransport(ctx.questions(), fail_statuses=[400])
    run_api("generate", transport=t, questions=[q])
    assert ctx.stores.main.get(main_job(ctx.cfg, ctx.prompts, q).key)["attempts"] == 1


def test_request_cap_counts_retries(ctx, run_api):
    q = ctx.questions()["nq_open"][0]
    t = MockTransport(ctx.questions(), fail_statuses=[500, 500])
    with pytest.raises(BudgetExceeded):
        run_api("generate", transport=t, questions=[q], max_requests=3)
    assert len(t.posts) == 3  # 2 failed + 1 success for main, then the cap stops sample 0


def test_usd_cap_checked_before_each_request(ctx, run_api):
    t = MockTransport(ctx.questions())
    with pytest.raises(BudgetExceeded):
        run_api("generate", transport=t, max_usd=0.0)
    assert t.posts == []


def test_model_check_failure_stops_before_any_request(ctx, run_api):
    t = MockTransport(ctx.questions(), unavailable_models={"gpt-4.1-mini-2025-04-14"})
    with pytest.raises(ModelUnavailable):
        run_api("generate", transport=t)
    assert t.posts == []


def test_prices_required_for_real_runs(ctx, tmp_path):
    empty = tmp_path / "p.json"
    empty.write_text(json.dumps({"gpt-4o-mini-2024-07-18": {"input_usd_per_1m_tokens": None}}))
    t = MockTransport(ctx.questions())
    with pytest.raises(PricesMissing):
        api_stage(ctx, "pilot", [], transport=t, confirm=True, max_requests=5, max_usd=1, prices_path=empty)
    assert t.gets == [] and t.posts == []
    with pytest.raises(PricesMissing):
        load_prices(["m"], tmp_path / "missing.json")


def test_shipped_price_config_is_empty_and_refused(cfg):
    with pytest.raises(PricesMissing):
        load_prices([cfg["models"]["answer"], cfg["models"]["judge"]])


def test_confirm_requires_caps(ctx, prices_path):
    with pytest.raises(ValueError):
        api_stage(ctx, "pilot", [], transport=MockTransport({}), confirm=True, prices_path=prices_path)


def test_dry_run_is_default_and_sends_nothing(ctx, prices_path):
    t = MockTransport(ctx.questions())
    res = api_stage(ctx, "pilot", [q for q in ctx.questions()["nq_open"][:2]], transport=t, prices_path=prices_path)
    assert res["dry_run"] and res["pending_requests"] == 22 and t.posts == [] and t.gets == []
    assert res["upper_bound_usd_without_retries"] > 0


def test_upper_estimate_is_conservative():
    payload = {"model": "m", "messages": [{"role": "user", "content": "héllo"}], "max_completion_tokens": 5}
    assert prompt_tokens_upper(payload) >= len("héllo".encode()) + 1
    b = Budget(10, 1.0, {"m": {"input_usd_per_1m_tokens": 1e6, "output_usd_per_1m_tokens": 0}})
    with pytest.raises(BudgetExceeded):
        b.before_request(payload)  # >= 1 USD upper estimate with a 1 USD cap


def test_cumulative_budget_spans_invocations_and_stages(ctx, run_api):
    qs = ctx.questions()["nq_open"][:2]
    run_api("generate", questions=qs)  # 22 attempts already logged
    t = MockTransport(ctx.questions())
    with pytest.raises(BudgetExceeded):
        run_api("judge", transport=t, questions=qs, max_requests=23, cumulative_budget=True)
    assert len(t.posts) == 1  # only one attempt left under the cumulative cap
    t2 = MockTransport(ctx.questions())
    run_api("judge", transport=t2, questions=qs, max_requests=23)  # per-invocation cap: unaffected
    assert len(t2.posts) >= 1


def test_prior_usage_counts_only_completion_attempts(ctx, run_api, cfg):
    from ttransfer.budget import prior_usage
    from ttransfer.demo import synthetic_prices
    run_api("generate", questions=ctx.questions()["nq_open"][:1], transport=MockTransport(ctx.questions(), fail_statuses=[500]))
    u = prior_usage(ctx.stores.attempts.records(), synthetic_prices(cfg))
    assert u["requests"] == 12 and u["usd"] > 0  # 11 successes + 1 retry; model checks excluded
