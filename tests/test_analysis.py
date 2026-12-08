import numpy as np
import pytest

from ttransfer.analysis import (accept_mask, analyze_split, clopper_pearson, compare, evaluate_policy,
                                paired_bootstrap, select_threshold, within_target)


def recs(rows):
    """rows: (score_conf, score_ent, status) with status in correct|incorrect|abstained."""
    out = []
    for i, (c, e, s) in enumerate(rows):
        elig = s in ("correct", "incorrect")
        out.append({"qid": f"q{i}", "confidence": c, "entropy": e, "eligible": elig,
                    "correct": (s == "correct") if elig else None, "complete": True})
    return out


def arr(scores, labels):
    s = np.array(scores, dtype=float)
    return s, np.ones(len(s), bool), np.array([l == "x" for l in labels])


def test_confidence_accepts_greater_equal():
    s = np.array([90, 80, 70, 60], float)
    assert accept_mask(s, np.ones(4, bool), 80, "ge").tolist() == [True, True, False, False]


def test_entropy_accepts_less_equal():
    s = np.array([0.0, 0.5, 0.69, 1.2])
    assert accept_mask(s, np.ones(4, bool), 0.5, "le").tolist() == [True, True, False, False]


def test_confidence_selection_known_answer():
    # sorted by confidence: 95 ok, 90 ok, 85 ok, 80 x, 70 ok, 60 x, 50 x
    s, e, err = arr([95, 90, 85, 80, 70, 60, 50], ["o", "o", "o", "x", "o", "x", "x"])
    sel = select_threshold(s, e, err, "ge")
    # t=85: 3 acc 0 err; t=80: 4 acc 1 err (25%); so best qualifying is 85
    assert sel["threshold"] == 85 and sel["accepted"] == 3 and sel["errors"] == 0 and sel["n_candidates"] == 7


def test_entropy_selection_known_answer():
    s, e, err = arr([0.0, 0.0, 0.1, 0.3, 0.9, 1.5], ["o", "o", "o", "o", "x", "x"])
    sel = select_threshold(s, e, err, "le")
    assert sel["threshold"] == pytest.approx(0.3) and sel["accepted"] == 4 and sel["n_candidates"] == 5


def test_ties_are_accepted_or_rejected_as_group():
    # three questions tied at 80: two correct, one wrong. 10 correct above.
    scores = [99] * 10 + [80, 80, 80]
    labels = ["o"] * 10 + ["o", "o", "x"]
    s, e, err = arr(scores, labels)
    sel = select_threshold(s, e, err, "ge")
    assert sel["threshold"] == 80 and sel["accepted"] == 13 and sel["n_candidates"] == 2  # 1/13 <= 10%
    # two wrong in the tie group: 2/11 > 10%, and the group cannot be split to accept 9
    s, e, err = arr([99] * 8 + [80, 80, 80], ["o"] * 8 + ["o", "x", "x"])
    sel = select_threshold(s, e, err, "ge")
    assert sel["threshold"] == 99 and sel["accepted"] == 8 and sel["errors"] == 0


def test_risk_target_compared_in_integers():
    assert within_target(1, 10, 1, 10) and within_target(3, 30, 1, 10) and within_target(0, 1, 1, 10)
    assert not within_target(2, 19, 1, 10) and not within_target(1, 9, 1, 10)
    s, e, err = arr([90] * 9 + [80], ["o"] * 9 + ["x"])
    assert select_threshold(s, e, err, "ge")["accepted"] == 10  # exactly 10% qualifies


def test_no_threshold_qualifies():
    s, e, err = arr([90, 80, 70], ["x", "x", "x"])
    sel = select_threshold(s, e, err, "ge")
    assert sel["available"] is False and sel["threshold"] is None and sel["n_candidates"] == 3


def test_ineligible_questions_never_accepted_but_counted_in_coverage():
    r = recs([(99, 0.0, "abstained"), (90, 0.0, "correct"), (80, 0.1, "correct"), (70, 0.2, "incorrect")])
    from ttransfer.analysis import arrays
    s, e, err = arrays(r, "confidence")
    sel = select_threshold(s, e, err, "ge")
    assert sel["accepted"] == 2 and sel["coverage"] == 0.5 and sel["n_questions"] == 4
    m = accept_mask(s, e, 0, "ge")
    assert m.tolist() == [False, True, True, True]


def test_zero_acceptance_on_test():
    tgt = recs([(50, 1.0, "correct"), (40, 1.2, "incorrect"), (30, 1.5, "abstained")])
    src = {"available": True, "threshold": 99.0}
    loc = {"available": True, "threshold": 40.0}
    c = compare(src, loc, tgt, "confidence", 1, 10, {"n_resamples": 50, "seed": 1})
    assert c["transferred"]["accepted"] == 0 and c["transferred"]["coverage"] == 0
    assert c["transferred"]["risk"] is None and c["transferred"]["risk_ci95_clopper_pearson"] is None
    assert c["risk_diff_pp"] is None and c["coverage_diff_pp"] == pytest.approx(-200 / 3)
    assert c["bootstrap"]["fraction_risk_diff_defined"] == 0 and c["bootstrap"]["risk_diff_pp_ci95_percentile"] is None


def test_clopper_pearson_known_values():
    lo, hi = clopper_pearson(0, 10)
    assert lo == 0 and hi == pytest.approx(1 - 0.025 ** 0.1)
    lo, hi = clopper_pearson(10, 10)
    assert hi == 1 and lo == pytest.approx(0.025 ** 0.1)
    assert clopper_pearson(0, 0) == (None, None)


def test_above_target_only_when_lower_bound_exceeds_target():
    m = np.ones(100, bool)
    err = np.zeros(100, bool)
    err[:15] = True  # 15% point estimate, CP lower ~8.6% -> not above target
    assert evaluate_policy(m, err)["above_target"] is False
    err[:25] = True  # 25%, CP lower ~16.9%
    assert evaluate_policy(m, err)["above_target"] is True


def test_paired_bootstrap_deterministic_and_paired():
    rng = np.random.default_rng(0)
    err = rng.random(200) < 0.2
    mt, ml = rng.random(200) < 0.6, rng.random(200) < 0.5
    a = paired_bootstrap(mt, ml, err, 300, 42)
    assert a == paired_bootstrap(mt, ml, err, 300, 42)
    same = paired_bootstrap(mt, mt, err, 300, 42)
    assert same["risk_diff_pp_ci95_percentile"] == [0.0, 0.0] and same["coverage_diff_pp_ci95_percentile"] == [0.0, 0.0]
    assert a["fraction_risk_diff_defined"] == 1.0


def test_bidirectional_transfer_uses_source_threshold_on_target_test():
    rng = np.random.default_rng(3)
    data = {}
    for ds, shift in (("nq_open", 0), ("trivia_qa", 15)):
        rows = []
        for i in range(100):
            ok = rng.random() < 0.6
            conf = int(min(100, (70 if ok else 40) + rng.integers(0, 30) + shift))
            rows.append((conf, float(rng.random()) if ok else float(1 + rng.random()), "correct" if ok else "incorrect"))
        data[ds] = [dict(r, qid=f"{ds}-{r['qid']}") for r in recs(rows)]
    split = {ds: {"calibration": [r["qid"] for r in data[ds][:30]], "test": [r["qid"] for r in data[ds][30:]]} for ds in data}
    cfg = {"risk_target": {"numerator": 1, "denominator": 10}, "bootstrap": {"n_resamples": 100, "seed": 0}}
    out = analyze_split(data, split, cfg, with_bootstrap=True)
    for sig in ("confidence", "semantic_entropy"):
        sel = out[sig]["calibration_selection"]
        tr = out[sig]["transfer"]
        assert set(tr) == {"nq_open->trivia_qa", "trivia_qa->nq_open"}
        assert tr["nq_open->trivia_qa"]["transferred_threshold"] == sel["nq_open"]["threshold"]
        assert tr["nq_open->trivia_qa"]["local_threshold"] == sel["trivia_qa"]["threshold"]
        assert tr["trivia_qa->nq_open"]["transferred_threshold"] == sel["trivia_qa"]["threshold"]
        for c in tr.values():
            assert c["transferred"]["n_questions"] == c["local"]["n_questions"] == 70
