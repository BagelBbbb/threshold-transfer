import json

from ttransfer import entropy
from ttransfer.generation import main_job, plan_generation, plan_judging
from ttransfer.nli import StubNLI
from ttransfer.pipeline import Context, nli_stage
from ttransfer.prompts import PromptTemplate, load_template
from ttransfer.store import JsonlStore
from ttransfer.synthetic import MockTransport


def test_second_run_hits_cache(ctx, run_api):
    _, t1 = run_api("generate")
    assert len(t1.posts) == 2 * 40 * 11
    _, t2 = run_api("generate")
    assert t2.posts == []
    run_api("judge")
    _, t3 = run_api("judge")
    assert t3.posts == []


def test_main_record_saves_rendered_prompt_and_hash(ctx, run_api):
    run_api("generate")
    q = ctx.questions()["nq_open"][0]
    rec = ctx.stores.main.get(main_job(ctx.cfg, ctx.prompts, q).key)
    assert rec["rendered_prompt"][-1]["content"].endswith(q["question"])
    assert rec["prompt_sha256"] == ctx.prompts["main"].sha256 and len(rec["rendered_prompt_sha256"]) == 64
    assert rec["model"] == "gpt-4o-mini-2024-07-18" and rec["request_params"]["temperature"] == 0
    assert rec["request_id"].startswith("req_synth_") and rec["system_fingerprint"] == "fp_synthetic"


def test_judge_prompt_change_invalidates_only_judge(ctx, run_api, cfg, paths):
    run_api("generate")
    run_api("judge")
    qs = [q for qs in ctx.questions().values() for q in qs]
    assert plan_judging(ctx.cfg, ctx.prompts, ctx.stores, qs) == []
    old = ctx.prompts["judge"]
    ctx.prompts["judge"] = PromptTemplate(old.name, old.text + "\nBe strict.", "changed-hash")
    assert plan_generation(ctx.cfg, ctx.prompts, ctx.stores, qs) == []  # generations preserved
    pending = plan_judging(ctx.cfg, ctx.prompts, ctx.stores, qs)
    answered = sum(1 for r in ctx.stores.main.records() if r["status"] == "answered")
    assert len(pending) == answered > 0


def test_main_prompt_change_invalidates_main_and_downstream_judge(ctx, run_api):
    run_api("generate")
    run_api("judge")
    qs = [q for qs in ctx.questions().values() for q in qs]
    old = ctx.prompts["main"]
    ctx.prompts["main"] = PromptTemplate(old.name, old.text + "\n", "changed")
    stages = {j.stage for j in plan_generation(ctx.cfg, ctx.prompts, ctx.stores, qs)}
    assert stages == {"main"}  # samples use a different template and stay cached


def test_cluster_rule_change_reuses_nli_pairs(ctx, run_api, monkeypatch):
    run_api("generate")
    stub = StubNLI()
    nli_stage(ctx, stub, log=lambda *_: None)
    n_pairs = len(ctx.stores.nli.records())
    assert n_pairs > 0 and len(stub.calls) == n_pairs
    monkeypatch.setattr(entropy, "CLUSTER_RULE_VERSION", "some-new-rule")
    stub2 = StubNLI()
    nli_stage(ctx, stub2, log=lambda *_: None)
    assert stub2.calls == []  # all pairwise predictions reused
    assert len(ctx.stores.nli.records()) == n_pairs
    assert {r["rule_version"] for r in ctx.stores.clusters.records()} == {entropy.CLUSTER_RULE_VERSION, "bidir-entail_all-members_earliest_abstain-cluster_v1"}


def test_nli_template_change_invalidates_pairs(ctx, run_api):
    run_api("generate")
    nli_stage(ctx, StubNLI(), log=lambda *_: None)
    ctx.prompts["nli"] = PromptTemplate("nli_input_v2", "Q: {{question}} A: {{answer}}", "other")
    stub = StubNLI()
    nli_stage(ctx, stub, log=lambda *_: None)
    assert stub.calls and all(p.startswith("Q: ") for p, _ in stub.calls)


def test_torn_line_is_ignored_and_paths_are_relative(tmp_path):
    s = JsonlStore(tmp_path, "x/y.jsonl", fsync=False)
    s.append({"key": "a", "v": 1})
    with open(s.path, "a") as f:
        f.write('{"key": "b", "v"')  # interrupted write
    s2 = JsonlStore(tmp_path, "x/y.jsonl")
    assert s2.get("a")["v"] == 1 and s2.get("b") is None
    s2.append({"key": "c", "v": 3})
    assert JsonlStore(tmp_path, "x/y.jsonl").get("c")["v"] == 3


def test_cache_contains_no_absolute_paths_and_is_portable(ctx, run_api, tmp_path, cfg):
    run_api("generate")
    run_api("judge")
    nli_stage(ctx, StubNLI(), log=lambda *_: None)
    for f in ctx.paths.cache_dir.rglob("*.jsonl"):
        assert str(tmp_path) not in f.read_text()
    # copy the cache and data elsewhere: everything is a cache hit
    import shutil
    from ttransfer.config import resolve_paths
    new = tmp_path / "moved"
    shutil.copytree(ctx.paths.cache_dir, new / "cache")
    shutil.copytree(ctx.paths.data_dir, new / "data")
    ctx2 = Context.create(cfg, resolve_paths(cfg, "synthetic", new / "data", new / "cache", new / "out"), fsync=False)
    qs = [q for qs in ctx2.questions().values() for q in qs]
    assert plan_generation(ctx2.cfg, ctx2.prompts, ctx2.stores, qs) == []
    assert plan_judging(ctx2.cfg, ctx2.prompts, ctx2.stores, qs) == []
    stub = StubNLI()
    nli_stage(ctx2, stub, log=lambda *_: None)
    assert stub.calls == []


def test_judge_key_depends_on_upstream_main_record(ctx, run_api):
    """Same answer text from a re-generated main call (new prompt) must not reuse the old judge label."""
    run_api("generate")
    run_api("judge")
    qs = [q for qs in ctx.questions().values() for q in qs]
    old = ctx.prompts["main"]
    ctx.prompts["main"] = PromptTemplate(old.name, old.text + "\n", "changed")
    run_api("generate")  # deterministic mock returns the same answers
    pending = plan_judging(ctx.cfg, ctx.prompts, ctx.stores, qs)
    assert pending and all(j.upstream["main_key"] != None for j in pending)
    answered = sum(1 for q in qs if ctx.stores.main.get(main_job(ctx.cfg, ctx.prompts, q).key)["status"] == "answered")
    assert len(pending) == answered
