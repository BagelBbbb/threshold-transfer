"""Human audit of judge labels: blinded worksheet export and agreement after label import."""

import csv
from pathlib import Path

from .generation import judge_job, main_job
from .hashing import hash_rank
from .parsing import OK
from .store import write_text

WORKSHEET_FIELDS = ["audit_item_id", "question", "main_answer", "reference_answers", "human_label"]


def select_audit_items(cfg, prompts, stores, questions):
    """Fixed-seed random sample among questions whose main answer was sent to the judge."""
    a = cfg["audit"]
    cands = []
    for q in questions:
        m = stores.main.get(main_job(cfg, prompts, q).key)
        if m and m["status"] == OK:
            cands.append((q, m))
    cands.sort(key=lambda qm: hash_rank(f"audit:{a['seed']}", qm[0]["qid"]))
    return cands[: a["n_per_dataset"]]


def export_worksheet(cfg, prompts, stores, questions, path):
    """Blinded: no judge labels, confidence, entropy, or other model-derived scores."""
    items = select_audit_items(cfg, prompts, stores, questions)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=WORKSHEET_FIELDS)
        w.writeheader()
        for q, m in items:
            w.writerow({"audit_item_id": q["qid"], "question": q["question"], "main_answer": m["answer"],
                        "reference_answers": " | ".join(q["reference_answers"]), "human_label": ""})
    write_text(path, path.read_text(encoding="utf-8"))  # pass through redaction
    return len(items)


def agreement(cfg, prompts, stores, questions, labels_path) -> dict:
    """labels CSV: audit_item_id, human_label in {correct, incorrect}. Pending until all labels exist."""
    items = select_audit_items(cfg, prompts, stores, questions)
    if not labels_path or not Path(labels_path).exists():
        return {"status": "pending", "n_items": len(items)}
    with open(labels_path, newline="", encoding="utf-8") as f:
        human = {r["audit_item_id"]: (r.get("human_label") or "").strip().lower() for r in csv.DictReader(f)}
    agree, labeled, bad = 0, 0, []
    for q, m in items:
        h = human.get(q["qid"], "")
        if h not in ("correct", "incorrect"):
            bad.append(q["qid"])
            continue
        j = stores.judge.get(judge_job(cfg, prompts, q, m).key)
        if not j or j["status"] not in ("correct", "incorrect"):
            bad.append(q["qid"])
            continue
        labeled += 1
        agree += h == j["status"]
    if bad:
        return {"status": "pending", "n_items": len(items), "n_labeled": labeled, "missing_or_invalid": bad}
    return {"status": "complete", "n_items": len(items), "agreement_count": agree, "agreement_rate": agree / len(items)}
