import pytest

from ttransfer.data import (DataError, check_unique_ids, load_primary_split, make_split, normalize_nq_open,
                            normalize_trivia_qa, sample_questions, validate_split)
from ttransfer.synthetic import make_raw_questions


def test_sampling_and_split_are_deterministic_and_order_independent():
    raw = make_raw_questions("nq_open", 1200)
    a = sample_questions(raw, 1000, seed=7)
    b = sample_questions(list(reversed(raw)), 1000, seed=7)
    assert [r["qid"] for r in a] == [r["qid"] for r in b]
    assert [r["qid"] for r in sample_questions(raw, 1000, seed=8)] != [r["qid"] for r in a]
    qids = [r["qid"] for r in a]
    s1, s2 = make_split(qids, 300, 700, 0), make_split(list(reversed(qids)), 300, 700, 0)
    assert s1 == s2
    assert len(s1["calibration"]) == 300 and len(s1["test"]) == 700
    validate_split(qids, s1, 300, 700)
    assert make_split(qids, 300, 700, 1) != s1


def test_duplicate_ids_rejected():
    raw = make_raw_questions("nq_open", 10)
    raw.append(dict(raw[0]))
    with pytest.raises(DataError, match="duplicate"):
        check_unique_ids(raw)
    with pytest.raises(DataError, match="duplicate"):
        make_split([r["qid"] for r in raw], 5, 6, 0)


def test_split_overlap_and_coverage_detected():
    qids = [f"q{i}" for i in range(10)]
    with pytest.raises(DataError, match="overlap"):
        validate_split(qids, {"calibration": qids[:4], "test": qids[3:]}, 4, 7)
    with pytest.raises(DataError, match="cover"):
        validate_split(qids, {"calibration": qids[:3], "test": qids[4:]}, 3, 6)


def test_primary_split_file_validates(ctx):
    split = load_primary_split(ctx.cfg, ctx.paths.data_dir)
    for ds in split:
        assert not set(split[ds]["calibration"]) & set(split[ds]["test"])


def test_normalizers_keep_all_answers_and_stable_ids():
    nq = normalize_nq_open([{"question": "who wrote x", "answer": ["A", "B", "A"]}], "validation")
    assert nq[0]["reference_answers"] == ["A", "B"] and nq[0]["answer_fields"]["answer"] == ["A", "B", "A"]
    assert nq[0]["qid"] == normalize_nq_open([{"question": "who wrote x", "answer": []}], "validation")[0]["qid"]
    tq = normalize_trivia_qa([{"question_id": "tc_1", "question": "q", "answer": {
        "value": "Paris", "aliases": ["Paris", "Paris, France"], "normalized_value": "paris",
        "normalized_aliases": ["paris", "paris france"]}}], "validation")
    assert tq[0]["qid"] == "trivia_qa-tc_1"
    assert tq[0]["reference_answers"] == ["Paris", "Paris, France"]
    assert tq[0]["answer_fields"]["normalized_aliases"] == ["paris", "paris france"]


def test_identical_duplicates_are_dropped_and_conflicting_qids_excluded():
    from ttransfer.data import drop_identical_duplicates
    a = {"qid": "x", "question": "q", "reference_answers": ["r"], "answer_fields": {"value": "r"}, "source_index": 0}
    c = {"qid": "y", "question": "q2", "reference_answers": ["s"], "answer_fields": {"value": "s"}, "source_index": 2}
    out, n, conflicting = drop_identical_duplicates([a, dict(a, source_index=1), c, dict(c, reference_answers=["t"])])
    assert [r["qid"] for r in out] == ["x"] and n == 1 and conflicting == ["y"]
