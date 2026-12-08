"""Threshold selection, paired transfer comparison, bootstrap, and repeated-split sensitivity.

Acceptance: confidence accepts score >= t; semantic entropy accepts score <= t. Only eligible
questions (answered by the main call and labeled by the judge) can be accepted; every test question,
including explicit abstentions, stays in the coverage denominator.
"""

import numpy as np
from scipy.stats import beta

SIGNALS = {"confidence": "ge", "semantic_entropy": "le"}
SCORE_FIELD = {"confidence": "confidence", "semantic_entropy": "entropy"}


def arrays(records, signal):
    field = SCORE_FIELD[signal]
    eligible = np.array([r["eligible"] for r in records], dtype=bool)
    scores = np.array([r[field] if r["eligible"] else np.nan for r in records], dtype=float)
    errors = np.array([r["eligible"] and r["correct"] is False for r in records], dtype=bool)
    return scores, eligible, errors


def accept_mask(scores, eligible, threshold, direction):
    if threshold is None:
        return np.zeros(len(scores), dtype=bool)
    with np.errstate(invalid="ignore"):
        cmp = scores >= threshold if direction == "ge" else scores <= threshold
    return eligible & cmp


def within_target(errors: int, accepted: int, num: int, den: int) -> bool:
    """errors / accepted <= num / den, compared in integers."""
    return errors * den <= num * accepted


def select_threshold(scores, eligible, errors, direction, num=1, den=10) -> dict:
    """Highest-coverage nonempty policy with empirical risk <= num/den. Tied scores move together."""
    cands = np.unique(scores[eligible])
    best = None
    for t in cands:
        m = accept_mask(scores, eligible, t, direction)
        acc, err = int(m.sum()), int((m & errors).sum())
        if acc > 0 and within_target(err, acc, num, den) and (best is None or acc > best["accepted"]):
            best = {"threshold": float(t), "accepted": acc, "errors": err}
    n = len(scores)
    out = {"available": best is not None, "n_candidates": int(len(cands)), "n_questions": n, "direction": direction}
    if best:
        out.update(best, coverage=best["accepted"] / n, risk=best["errors"] / best["accepted"])
    else:
        out.update(threshold=None, accepted=0, errors=0, coverage=None, risk=None)
    return out


def clopper_pearson(k: int, n: int, alpha: float = 0.05):
    if n == 0:
        return None, None
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def evaluate_policy(mask, errors, num=1, den=10) -> dict:
    n, acc, err = len(mask), int(mask.sum()), int((mask & errors).sum())
    lo, hi = clopper_pearson(err, acc)
    return {"n_questions": n, "accepted": acc, "errors": err, "coverage": acc / n,
            "risk": err / acc if acc else None, "risk_ci95_clopper_pearson": [lo, hi] if acc else None,
            "above_target": bool(acc and lo > num / den)}


def paired_bootstrap(mask_t, mask_l, errors, n_resamples: int, seed: int) -> dict:
    """Resample test questions with replacement; both policies see identical resamples; thresholds fixed."""
    rng = np.random.default_rng(seed)
    n = len(errors)
    w_acc_t, w_err_t = mask_t.astype(float), (mask_t & errors).astype(float)
    w_acc_l, w_err_l = mask_l.astype(float), (mask_l & errors).astype(float)
    rd, cd = [], []
    for _ in range(n_resamples):
        counts = np.bincount(rng.integers(0, n, n), minlength=n)
        at, et, al, el = counts @ w_acc_t, counts @ w_err_t, counts @ w_acc_l, counts @ w_err_l
        cd.append((at - al) / n * 100)
        if at > 0 and al > 0:
            rd.append((et / at - el / al) * 100)
    def ci(v):
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else None
    return {"n_resamples": n_resamples, "seed": seed, "fraction_risk_diff_defined": len(rd) / n_resamples,
            "risk_diff_pp_ci95_percentile": ci(rd), "coverage_diff_pp_ci95_percentile": ci(cd)}


def compare(transferred_sel, local_sel, test_records, signal, num, den, bootstrap=None) -> dict:
    scores, eligible, errors = arrays(test_records, signal)
    d = SIGNALS[signal]
    out = {"transferred_threshold": transferred_sel["threshold"], "local_threshold": local_sel["threshold"],
           "available": transferred_sel["available"] and local_sel["available"]}
    if not out["available"]:
        out["reason"] = "no qualifying calibration threshold for " + ", ".join(
            name for name, s in (("transferred", transferred_sel), ("local", local_sel)) if not s["available"])
        return out
    mt = accept_mask(scores, eligible, transferred_sel["threshold"], d)
    ml = accept_mask(scores, eligible, local_sel["threshold"], d)
    pt, pl = evaluate_policy(mt, errors, num, den), evaluate_policy(ml, errors, num, den)
    out.update(transferred=pt, local=pl,
               risk_diff_pp=(pt["risk"] - pl["risk"]) * 100 if pt["risk"] is not None and pl["risk"] is not None else None,
               coverage_diff_pp=(pt["coverage"] - pl["coverage"]) * 100)
    if bootstrap:
        out["bootstrap"] = paired_bootstrap(mt, ml, errors, bootstrap["n_resamples"], bootstrap["seed"])
    return out


def analyze_split(records_by_ds: dict, split: dict, cfg, with_bootstrap: bool) -> dict:
    num, den = cfg["risk_target"]["numerator"], cfg["risk_target"]["denominator"]
    by_id = {ds: {r["qid"]: r for r in recs} for ds, recs in records_by_ds.items()}
    part = {ds: {p: [by_id[ds][q] for q in split[ds][p]] for p in ("calibration", "test")} for ds in records_by_ds}
    out = {}
    for signal, d in SIGNALS.items():
        sel = {ds: select_threshold(*arrays(part[ds]["calibration"], signal), d, num, den) for ds in part}
        directions = {}
        for src in part:
            for tgt in part:
                if src != tgt:
                    directions[f"{src}->{tgt}"] = compare(sel[src], sel[tgt], part[tgt]["test"], signal, num, den,
                                                          cfg["bootstrap"] if with_bootstrap else None)
        out[signal] = {"calibration_selection": sel, "transfer": directions}
    return out


def summarize_repeats(repeats: list) -> dict:
    summary = {}
    for signal in SIGNALS:
        for direction in repeats[0]["result"][signal]["transfer"]:
            vals = [r["result"][signal]["transfer"][direction] for r in repeats]
            rd = [v["risk_diff_pp"] for v in vals if v.get("risk_diff_pp") is not None]
            cd = [v["coverage_diff_pp"] for v in vals if v.get("available")]
            summary[f"{signal}:{direction}"] = {
                "n_repeats": len(vals), "n_available": sum(v["available"] for v in vals), "n_risk_diff_defined": len(rd),
                "risk_diff_pp": _describe(rd), "coverage_diff_pp": _describe(cd)}
    return summary


def _describe(v):
    if not v:
        return None
    a = np.array(v)
    return {"mean": float(a.mean()), "median": float(np.median(a)), "min": float(a.min()), "max": float(a.max()),
            "p2.5": float(np.percentile(a, 2.5)), "p97.5": float(np.percentile(a, 97.5))}
