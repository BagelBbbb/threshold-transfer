import builtins
import math

import pytest

from ttransfer.entropy import cluster_answers, compute_for_question, semantic_entropy
from ttransfer.generation import sample_jobs
from ttransfer.nli import ENTAILMENT, NEUTRAL, CachedNLI, DebertaNLI, NLIConfigError, StubNLI
from ttransfer.parsing import ABSTAINED, OK, PARSE_FAILURE


def eq_from(pairs):
    s = {frozenset(p) for p in pairs}
    return lambda a, b: a == b or frozenset((a, b)) in s


def test_non_transitive_equivalence_requires_all_members():
    # A~B, B~C, but A!~C: C cannot join {A, B}
    clusters = cluster_answers([(0, "A"), (1, "B"), (2, "C")], eq_from([("A", "B"), ("B", "C")]))
    assert [c["members"] for c in clusters] == [[0, 1], [2]]


def test_earliest_qualifying_cluster_wins():
    # X~Z and Y~Z, X!~Y -> Z joins X's cluster (earliest)
    clusters = cluster_answers([(0, "X"), (1, "Y"), (2, "Z")], eq_from([("X", "Z"), ("Y", "Z")]))
    assert [c["members"] for c in clusters] == [[0, 2], [1]]


def test_processing_follows_sample_order_and_abstentions_cluster_separately():
    calls = []

    def eq(a, b):
        calls.append((a, b))
        return a == b

    clusters = cluster_answers([(2, "a"), (0, None), (1, "a"), (3, None)], eq)
    assert clusters == [{"members": [1, 2], "abstention": False}, {"members": [0, 3], "abstention": True}]
    assert all(None not in c for c in calls)


def test_entropy_values():
    assert semantic_entropy([10]) == 0.0
    assert semantic_entropy([5, 5]) == pytest.approx(math.log(2))
    assert semantic_entropy([1] * 10) == pytest.approx(math.log(10))
    sizes = [3, 3, 2, 1, 1]
    expected = -sum(n / 10 * math.log(n / 10) for n in sizes)
    assert semantic_entropy(sizes) == pytest.approx(expected)
    # identical multisets in different order give bit-identical values (tie handling)
    assert semantic_entropy([1, 2, 7]) == semantic_entropy([7, 1, 2]) == semantic_entropy([2, 7, 1])


def _put_samples(ctx, q, answers):
    for job, a in zip(sample_jobs(ctx.cfg, ctx.prompts, q), answers):
        status = a if a in (PARSE_FAILURE, "request_failure") else (ABSTAINED if a is None else OK)
        ctx.stores.samples.append({"key": job.key, "qid": q["qid"], "sample_index": job.sample_index, "status": status,
                                   "answer": a if status == OK else None})


@pytest.mark.parametrize("entailing_direction", ["forward", "backward"])
def test_bidirectional_entailment_with_question_in_both_inputs(ctx, entailing_direction):
    q = ctx.questions()["nq_open"][0]
    tpl = ctx.prompts["nli"]
    pa, pb = tpl.render_text(question=q["question"], answer="Paris"), tpl.render_text(question=q["question"], answer="Paris, France")
    # one-directional entailment only (either direction) -> not equivalent
    fwd = entailing_direction == "forward"
    stub = StubNLI({(pa, pb): ENTAILMENT if fwd else NEUTRAL, (pb, pa): NEUTRAL if fwd else ENTAILMENT})
    _put_samples(ctx, q, ["Paris"] * 5 + ["Paris, France"] * 4 + [None])
    rec = compute_for_question(ctx.cfg, ctx.prompts, ctx.stores, CachedNLI(stub, ctx.stores.nli, tpl), q)
    assert rec["status"] == "ok"
    assert rec["cluster_sizes"] == [5, 4, 1]
    assert rec["entropy"] == pytest.approx(semantic_entropy([5, 4, 1]))
    assert stub.calls and all(p.startswith(q["question"]) and h.startswith(q["question"]) for p, h in stub.calls)
    assert {(pa, pb), (pb, pa)} <= set(stub.calls)


def test_both_directions_entail_merges(ctx):
    q = ctx.questions()["nq_open"][1]
    tpl = ctx.prompts["nli"]
    pa, pb = (tpl.render_text(question=q["question"], answer=a) for a in ("Paris", "Paris, France"))
    stub = StubNLI({(pa, pb): ENTAILMENT, (pb, pa): ENTAILMENT})
    _put_samples(ctx, q, ["Paris"] * 5 + ["Paris, France"] * 5)
    rec = compute_for_question(ctx.cfg, ctx.prompts, ctx.stores, CachedNLI(stub, ctx.stores.nli, tpl), q)
    assert rec["cluster_sizes"] == [10] and rec["entropy"] == 0.0


def test_all_abstentions_and_failures(ctx):
    q1, q2, q3 = ctx.questions()["trivia_qa"][:3]
    nli = CachedNLI(StubNLI(), ctx.stores.nli, ctx.prompts["nli"])
    _put_samples(ctx, q1, [None] * 10)
    r1 = compute_for_question(ctx.cfg, ctx.prompts, ctx.stores, nli, q1)
    assert r1["status"] == "ok" and r1["clusters"] == [{"members": list(range(10)), "abstention": True}] and r1["entropy"] == 0.0
    _put_samples(ctx, q2, ["a"] * 9 + [PARSE_FAILURE])
    r2 = compute_for_question(ctx.cfg, ctx.prompts, ctx.stores, nli, q2)
    assert r2["status"] == "incomplete" and r2["entropy"] is None
    _put_samples(ctx, q3, ["a"] * 9 + ["request_failure"])
    assert compute_for_question(ctx.cfg, ctx.prompts, ctx.stores, nli, q3)["status"] == "incomplete"


def test_missing_samples_not_cached(ctx):
    q = ctx.questions()["trivia_qa"][5]
    nli = CachedNLI(StubNLI(), ctx.stores.nli, ctx.prompts["nli"])
    assert compute_for_question(ctx.cfg, ctx.prompts, ctx.stores, nli, q)["status"] == "missing"
    assert ctx.stores.clusters.records() == []


def test_deberta_requires_revision_before_loading(monkeypatch):
    real_import = builtins.__import__

    def guard(name, *a, **k):
        if name.startswith(("torch", "transformers")):
            raise AssertionError("must not import heavy deps before revision check")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", guard)
    for rev in (None, ""):
        with pytest.raises(NLIConfigError):
            DebertaNLI("microsoft/deberta-large-mnli", rev)
    DebertaNLI("microsoft/deberta-large-mnli", "0123abc")  # constructing is lazy: no import
