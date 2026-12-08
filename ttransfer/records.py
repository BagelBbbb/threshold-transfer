"""Assemble per-question analysis records from the caches (no API access)."""

from .entropy import CLUSTER_RULE_VERSION
from .generation import MISSING, judge_job, main_job
from .hashing import stable_hash
from .parsing import ABSTAINED, OK


def _cluster_record(cfg, prompts, stores, q, nli_backend_id, nli_revision, nli_template):
    """Find the cluster record matching the current sample keys and NLI configuration."""
    from .generation import sample_jobs
    jobs = sample_jobs(cfg, prompts, q)
    recs = [stores.samples.get(j.key) for j in jobs]
    key = stable_hash({"stage": "clusters", "qid": q["qid"], "rule_version": CLUSTER_RULE_VERSION,
                       "nli_backend": nli_backend_id, "nli_revision": nli_revision,
                       "nli_template_sha256": nli_template.sha256, "upstream_sample_keys": [j.key for j in jobs],
                       "upstream_answers": [r["answer"] if r else None for r in recs],
                       "upstream_status": [r["status"] if r else MISSING for r in recs]})
    return stores.clusters.get(key)


def build_records(cfg, prompts, stores, questions, nli_backend_id, nli_revision):
    out = []
    for q in questions:
        main = stores.main.get(main_job(cfg, prompts, q).key)
        main_status = main["status"] if main else MISSING
        judge_status, correct = None, None
        if main_status == OK:
            jj = judge_job(cfg, prompts, q, main)
            j = stores.judge.get(jj.key)
            judge_status = j["status"] if j else MISSING
            if judge_status in ("correct", "incorrect"):
                correct = judge_status == "correct"
        cl = _cluster_record(cfg, prompts, stores, q, nli_backend_id, nli_revision, prompts["nli"])
        entropy_status = cl["status"] if cl else MISSING
        complete = (main_status == ABSTAINED or (main_status == OK and correct is not None)) and entropy_status == "ok"
        out.append({
            "qid": q["qid"], "dataset": q.get("dataset"), "main_status": main_status,
            "confidence": main["confidence"] if main_status in (OK, ABSTAINED) else None,
            "judge_status": judge_status, "correct": correct,
            "entropy_status": entropy_status, "entropy": cl["entropy"] if cl and cl["status"] == "ok" else None,
            "eligible": main_status == OK and correct is not None,
            "complete": complete,
        })
    return out


def status_counts(records) -> dict:
    def count(field):
        c = {}
        for r in records:
            c[str(r[field])] = c.get(str(r[field]), 0) + 1
        return c
    return {"n": len(records), "main_status": count("main_status"), "judge_status": count("judge_status"),
            "entropy_status": count("entropy_status"), "complete": sum(r["complete"] for r in records)}
