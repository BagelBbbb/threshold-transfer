import json
import re

import pytest

from ttransfer.config import apply_profile, load_config
from ttransfer.generation import main_job, sample_jobs
from ttransfer.local import LOCAL_DECODING, LocalConfigError, request_seed, run_local_stage
from ttransfer.nli import StubNLI
from ttransfer.pipeline import all_questions, api_stage, compute_analysis, nli_stage

ANSWER, JUDGE = "Org/answer-model", "Org/judge-model"


def localize(cfg, revisions=True):
    cfg["inference"] = {"backend": "local"}
    cfg["models"] = {"answer": ANSWER, "judge": JUDGE}
    cfg["local"]["revisions"] = {ANSWER: "a" * 40, JUDGE: "b" * 40} if revisions else {}
    cfg["nli"]["revision"] = "c" * 40
    return cfg


class FakeEngine:
    """Answers from the reference list in the prompt-free way the mock API does: by question text."""

    def __init__(self, model, revision, dtype, answers, resolved=None):
        self.model, self.revision, self.dtype, self.answers = model, revision, dtype, answers
        self.resolved = revision if resolved is None else resolved
        self.rows, self.closed = [], False

    def info(self):
        return {"model": self.model, "requested_revision": self.revision, "resolved_revision": self.resolved}

    def generate(self, rows):
        self.rows.extend(rows)
        out = []
        for r in rows:
            user = r["messages"][-1]["content"]
            if self.model == JUDGE:
                assert r["prefill"] == '{"correct":'
                text = '{"correct": %s}' % ("true" if "Proposed answer: right" in user else "false")
            else:
                q = re.search(r"Question: (.*)$", user, re.S).group(1).strip()
                assert r["prefill"] == '{"answer":'
                ans = "right" if self.answers[q] else "wrong"
                text = json.dumps({"answer": ans, "confidence": 90} if "confidence" in user else
                                  {"answer": ans if r["seed"] % 3 else "other"})
            out.append({"content": text, "finish_reason": "stop", "prompt_tokens": 10, "completion_tokens": 5})
        return out

    def close(self):
        self.closed = True


@pytest.fixture
def local_ctx(ctx):
    localize(ctx.cfg)
    return ctx


@pytest.fixture
def factory(local_ctx):
    answers = {q["question"]: i % 4 != 0 for i, q in enumerate(all_questions(local_ctx))}
    made = []

    def make(model, revision, dtype, **kw):
        made.append(FakeEngine(model, revision, dtype, answers, **kw))
        return made[-1]
    make.made = made
    return make


def test_local_payload_is_separate_from_api_payload(ctx):
    q = all_questions(ctx)[0]
    api_key = main_job(ctx.cfg, ctx.prompts, q).key
    localize(ctx.cfg)
    job = main_job(ctx.cfg, ctx.prompts, q)
    p = job.payload
    assert p["backend"] == "local" and p["model"] == ANSWER and p["revision"] == "a" * 40
    assert p["assistant_prefill"] == '{"answer":' and p["decoding"] == LOCAL_DECODING and p["max_new_tokens"] == 100
    assert "response_format" not in p and job.key != api_key
    seeds = [request_seed(j.key) for j in sample_jobs(ctx.cfg, ctx.prompts, q)]
    assert len(set(seeds)) == len(seeds) == 10


def test_local_generate_judge_resume_and_run_log(local_ctx, factory):
    qs = all_questions(local_ctx)
    res = run_local_stage(local_ctx, "generate", qs, factory, batch_size=7, log=lambda *_: None)
    assert res["pending_requests"] == len(qs) * 11 and [e.model for e in factory.made] == [ANSWER]
    assert factory.made[0].closed
    temps = {r["temperature"] for r in factory.made[0].rows}
    assert temps == {0, 0.7}
    res = run_local_stage(local_ctx, "judge", qs, factory, log=lambda *_: None)
    assert res["models"][JUDGE]["completed"] == len(qs)
    rec = local_ctx.stores.main.get(main_job(local_ctx.cfg, local_ctx.prompts, qs[0]).key)
    assert rec["status"] == "answered" and rec["backend"] == "local" and rec["request_params"]["revision"] == "a" * 40
    runs = local_ctx.stores.local_runs.records()
    assert {(r["event"], r["model"]) for r in runs} == {("start", ANSWER), ("end", ANSWER), ("start", JUDGE), ("end", JUDGE)}
    # resume: nothing pending, no engine is loaded
    n_made = len(factory.made)
    assert run_local_stage(local_ctx, "generate", qs, factory, log=lambda *_: None)["pending_requests"] == 0
    assert run_local_stage(local_ctx, "judge", qs, factory, log=lambda *_: None)["pending_requests"] == 0
    assert len(factory.made) == n_made


def test_local_records_feed_nli_and_analysis(local_ctx, factory):
    qs = all_questions(local_ctx)
    for stage in ("generate", "judge"):
        run_local_stage(local_ctx, stage, qs, factory, log=lambda *_: None)
    nli_stage(local_ctx, StubNLI(), log=lambda *_: None)
    res = compute_analysis(local_ctx, StubNLI.backend_id, StubNLI.revision)
    assert all(c["complete"] == c["n"] for c in res["status_counts"].values())


def test_unpinned_or_mismatched_revision_refuses_before_any_record(ctx, factory):
    localize(ctx.cfg, revisions=False)
    with pytest.raises(LocalConfigError, match="unpinned"):
        run_local_stage(ctx, "generate", all_questions(ctx), factory, log=lambda *_: None)
    assert factory.made == []
    localize(ctx.cfg)
    with pytest.raises(LocalConfigError, match="loaded revision"):
        run_local_stage(ctx, "generate", all_questions(ctx),
                        lambda m, r, d: factory(m, r, d, resolved="f" * 40), log=lambda *_: None)
    assert ctx.stores.main.records() == []


def test_api_stage_refuses_local_profile(local_ctx):
    with pytest.raises(RuntimeError, match="local backend"):
        api_stage(local_ctx, "generate", all_questions(local_ctx))


def test_local200_profile_shares_budget200_selection_with_its_own_cache():
    base = load_config()
    b200, l200 = apply_profile(base, "budget200"), apply_profile(base, "local200")
    assert base["profiles"]["local200"]["data_dir"] == base["profiles"]["budget200"]["data_dir"]
    assert base["profiles"]["local200"]["cache_dir"] not in {p["cache_dir"] for n, p in base["profiles"].items() if n != "local200"}
    assert (l200["sampling"], l200["splits"]) == (b200["sampling"], b200["splits"])
    assert l200["inference"]["backend"] == "local" and base["inference"]["backend"] == "openai"
    for model in (l200["models"]["answer"], l200["models"]["judge"]):
        assert re.fullmatch(r"[0-9a-f]{40}", l200["local"]["revisions"][model])
    assert re.fullmatch(r"[0-9a-f]{40}", l200["nli"]["revision"])


def test_row_sampler_is_per_row_deterministic():
    torch = pytest.importorskip("torch")
    from ttransfer.local import _RowSampler
    scores = torch.randn(3, 50)
    scores[2] = scores[1]
    picks = []
    for _ in range(2):
        s = _RowSampler(torch, [0, 0.7, 0.7], [1, 2, 2], "cpu")
        picks.append([s(None, scores).argmax(-1).tolist() for _ in range(5)])
    assert picks[0] == picks[1]
    assert all(row[0] == int(scores[0].argmax()) for row in picks[0])
    assert all(row[1] == row[2] for row in picks[0])  # same seed and logits -> same sample


class MalformedSometimes(FakeEngine):
    """Malformed output for about 1 in 4 sample draws (chosen by seed); main answers stay well formed."""

    def generate(self, rows):
        out = super().generate(rows)
        for r, o in zip(rows, out):
            if self.model == ANSWER and r["temperature"] > 0 and r["seed"] % 4 == 0:
                o["content"] = '{"answer": "x"} trailing'
        return out


def test_malformed_samples_are_redrawn_up_to_the_cap(local_ctx, factory):
    from ttransfer.local import draw_seed, pending_redraws
    from ttransfer.store import read_jsonl
    local_ctx.cfg["local"]["max_sample_draws"] = 3
    qs = all_questions(local_ctx)
    answers = {q["question"]: True for q in qs}
    res = run_local_stage(local_ctx, "generate", qs, lambda m, r, d: MalformedSometimes(m, r, d, answers), log=lambda *_: None)
    recs = local_ctx.stores.samples.records()
    assert res["models"][ANSWER]["redraws"] > 0 and len(recs) == len(qs) * 10
    for r in recs:
        assert r["seed"] == draw_seed(r["key"], r["draw"])
        assert r["status"] != "parse_failure" or r["draw"] == 3
    assert pending_redraws(local_ctx.cfg, local_ctx.prompts, local_ctx.stores, qs, 3) == []
    lines = read_jsonl(local_ctx.stores.samples.path)
    assert len(lines) == len(qs) * 10 + res["models"][ANSWER]["redraws"]  # every draw is kept
    assert all(r["draw"] == 1 for r in local_ctx.stores.main.records())


def test_no_redraws_without_the_setting(local_ctx, factory):
    local_ctx.cfg["local"].pop("max_sample_draws", None)
    qs = all_questions(local_ctx)
    answers = {q["question"]: True for q in qs}
    res = run_local_stage(local_ctx, "generate", qs, lambda m, r, d: MalformedSometimes(m, r, d, answers), log=lambda *_: None)
    assert res["models"][ANSWER]["redraws"] == 0
    assert any(r["status"] == "parse_failure" for r in local_ctx.stores.samples.records())
