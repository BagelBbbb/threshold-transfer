"""Semantic clustering of the 10 entropy samples and semantic entropy.

Rules (version CLUSTER_RULE_VERSION):
* NLI inputs are the question followed by the answer, for both premise and hypothesis.
* Two answers are equivalent only if NLI predicts entailment in both directions.
* Samples are processed in sample-index order; a new answer joins a cluster only if it is equivalent
  to every current member, choosing the earliest qualifying cluster; otherwise it starts a new one.
* Explicit abstentions form one separate cluster and skip equivalence checks.
* Any request or parse failure among the samples makes the record incomplete (no entropy).
H = -sum_c p_c ln p_c over cluster proportions of the 10 samples (main answer excluded).
"""

import math
from datetime import datetime, timezone

from .generation import MISSING, REQUEST_FAILURE, sample_jobs
from .hashing import stable_hash
from .nli import ENTAILMENT
from .parsing import ABSTAINED, OK, PARSE_FAILURE

CLUSTER_RULE_VERSION = "bidir-entail_all-members_earliest_abstain-cluster_v1"


def cluster_answers(samples, equivalent):
    """samples: list of (sample_index, answer_or_None) in sample order. Returns list of clusters."""
    clusters, abstain = [], []
    for idx, answer in sorted(samples, key=lambda s: s[0]):
        if answer is None:
            abstain.append(idx)
            continue
        for c in clusters:
            if all(equivalent(answer, member_answer) for _, member_answer in c):
                c.append((idx, answer))
                break
        else:
            clusters.append([(idx, answer)])
    out = [{"members": [i for i, _ in c], "abstention": False} for c in clusters]
    if abstain:
        out.append({"members": abstain, "abstention": True})
    return out


def semantic_entropy(cluster_sizes) -> float:
    """Sizes are sorted first so that equal multisets give bit-identical floats (needed for tie handling)."""
    total = sum(cluster_sizes)
    h = 0.0
    for n in sorted(cluster_sizes, reverse=True):
        p = n / total
        h -= p * math.log(p)
    return h + 0.0  # normalize -0.0


def nli_text(template, question, answer):
    return template.render_text(question=question, answer=answer)


def compute_for_question(cfg, prompts, stores, cached_nli, q) -> dict:
    jobs = sample_jobs(cfg, prompts, q)
    recs = [stores.samples.get(j.key) for j in jobs]
    statuses = [r["status"] if r else MISSING for r in recs]
    upstream = [j.key for j in jobs]
    key = stable_hash({"stage": "clusters", "qid": q["qid"], "rule_version": CLUSTER_RULE_VERSION,
                       "nli_backend": cached_nli.backend.backend_id, "nli_revision": cached_nli.backend.revision,
                       "nli_template_sha256": cached_nli.template.sha256, "upstream_sample_keys": upstream,
                       "upstream_answers": [r["answer"] if r else None for r in recs], "upstream_status": statuses})
    cached = stores.clusters.get(key)
    if cached is not None:
        return cached
    rec = {"key": key, "stage": "clusters", "qid": q["qid"], "dataset": q.get("dataset"),
           "rule_version": CLUSTER_RULE_VERSION, "nli_backend": cached_nli.backend.backend_id,
           "nli_revision": cached_nli.backend.revision, "upstream_sample_keys": upstream,
           "sample_statuses": statuses, "clusters": None, "cluster_sizes": None, "entropy": None,
           "created_at": datetime.now(timezone.utc).isoformat()}
    if MISSING in statuses:
        return dict(rec, status="missing")  # not cached: will be recomputed once samples exist
    if REQUEST_FAILURE in statuses or PARSE_FAILURE in statuses:
        rec["status"] = "incomplete"
    else:
        assert set(statuses) <= {OK, ABSTAINED}
        texts = {}
        for r in recs:
            if r["status"] == OK:
                texts.setdefault(r["answer"], nli_text(cached_nli.template, q["question"], r["answer"]))
        answers = [r["answer"] for r in recs if r["status"] == OK]
        uniq = list(texts)
        pairs = [(texts[a], texts[b]) for a in uniq for b in uniq if a != b or answers.count(a) > 1]
        labels = cached_nli.predict(q["qid"], pairs) if pairs else {}

        def equivalent(a, b):
            return labels[(texts[a], texts[b])] == ENTAILMENT and labels[(texts[b], texts[a])] == ENTAILMENT

        clusters = cluster_answers([(r["sample_index"], r["answer"] if r["status"] == OK else None) for r in recs], equivalent)
        sizes = [len(c["members"]) for c in clusters]
        rec.update(status="ok", clusters=clusters, cluster_sizes=sizes, entropy=semantic_entropy(sizes))
    stores.clusters.append(rec)
    return rec


def run_semantic_entropy(cfg, prompts, stores, cached_nli, questions, progress=None):
    out = []
    for i, q in enumerate(questions):
        out.append(compute_for_question(cfg, prompts, stores, cached_nli, q))
        if progress:
            progress(i + 1, len(questions))
    return out
