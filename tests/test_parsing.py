import pytest

from ttransfer.parsing import ABSTAINED, OK, PARSE_FAILURE, parse_judge, parse_main, parse_sample


@pytest.mark.parametrize("content,status,answer,conf", [
    ('{"answer": "Paris", "confidence": 90}', OK, "Paris", 90),
    ('{"answer": null, "confidence": 0}', ABSTAINED, None, 0),
    ('{"answer": "x", "confidence": 100}', OK, "x", 100),
])
def test_main_valid(content, status, answer, conf):
    p = parse_main(content)
    assert (p.status, p.answer, p.confidence) == (status, answer, conf)


@pytest.mark.parametrize("content,err", [
    ("not json", "invalid_json"),
    ('```json\n{"answer": "x", "confidence": 5}\n```', "invalid_json"),
    ('["x", 5]', "not_a_json_object"),
    ('{"answer": "x"}', "missing_field"),
    ('{"confidence": 5}', "missing_field"),
    ('{"answer": "x", "confidence": 5, "why": "y"}', "unexpected_field"),
    ('{"answer": "x", "confidence": 90.0}', "confidence_not_integer"),
    ('{"answer": "x", "confidence": 90.5}', "confidence_not_integer"),
    ('{"answer": "x", "confidence": "90"}', "confidence_not_integer"),
    ('{"answer": "x", "confidence": true}', "confidence_not_integer"),
    ('{"answer": "x", "confidence": 101}', "confidence_out_of_range"),
    ('{"answer": "x", "confidence": -1}', "confidence_out_of_range"),
    ('{"answer": null, "confidence": 150}', "confidence_out_of_range"),
    ('{"answer": 42, "confidence": 5}', "answer_not_string_or_null"),
    ('{"answer": "  ", "confidence": 5}', "empty_answer"),
    (None, "no_text_content"),
])
def test_main_parse_failures_are_not_repaired(content, err):
    p = parse_main(content)
    assert p.status == PARSE_FAILURE and p.error.startswith(err)
    assert p.confidence is None and p.answer is None


def test_sample_and_judge():
    assert parse_sample('{"answer": null}').status == ABSTAINED
    assert parse_sample('{"answer": "a"}').answer == "a"
    assert parse_sample('{"answer": "a", "confidence": 3}').status == PARSE_FAILURE
    assert parse_judge('{"correct": true}').status == "correct"
    assert parse_judge('{"correct": false}').status == "incorrect"
    assert parse_judge('{"correct": "yes"}').status == PARSE_FAILURE
    assert parse_judge('{"correct": 1}').status == PARSE_FAILURE
