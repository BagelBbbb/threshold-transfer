"""Strict parsers for model outputs. Values are never clipped, rounded, or repaired."""

import json
from dataclasses import dataclass
from typing import Optional

OK = "answered"
ABSTAINED = "abstained"
PARSE_FAILURE = "parse_failure"


@dataclass
class Parsed:
    status: str
    answer: Optional[str] = None
    confidence: Optional[int] = None
    correct: Optional[bool] = None
    error: Optional[str] = None


def _object(content, fields):
    if not isinstance(content, str):
        return None, "no_text_content"
    try:
        obj = json.loads(content)
    except (json.JSONDecodeError, ValueError):
        return None, "invalid_json"
    if not isinstance(obj, dict):
        return None, "not_a_json_object"
    missing = [k for k in fields if k not in obj]
    if missing:
        return None, f"missing_field:{','.join(missing)}"
    extra = sorted(set(obj) - set(fields))
    if extra:
        return None, f"unexpected_field:{','.join(extra)}"
    return obj, None


def _answer(obj):
    a = obj["answer"]
    if a is None:
        return ABSTAINED, None, None
    if not isinstance(a, str):
        return None, None, "answer_not_string_or_null"
    if not a.strip():
        return None, None, "empty_answer"
    return OK, a, None


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def parse_main(content) -> Parsed:
    obj, err = _object(content, ("answer", "confidence"))
    if err:
        return Parsed(PARSE_FAILURE, error=err)
    status, answer, err = _answer(obj)
    if err:
        return Parsed(PARSE_FAILURE, error=err)
    c = obj["confidence"]
    if not _is_int(c):
        return Parsed(PARSE_FAILURE, error="confidence_not_integer")
    if not 0 <= c <= 100:
        return Parsed(PARSE_FAILURE, error="confidence_out_of_range")
    return Parsed(status, answer=answer, confidence=c)


def parse_sample(content) -> Parsed:
    obj, err = _object(content, ("answer",))
    if err:
        return Parsed(PARSE_FAILURE, error=err)
    status, answer, err = _answer(obj)
    if err:
        return Parsed(PARSE_FAILURE, error=err)
    return Parsed(status, answer=answer)


def parse_judge(content) -> Parsed:
    obj, err = _object(content, ("correct",))
    if err:
        return Parsed(PARSE_FAILURE, error=err)
    if not isinstance(obj["correct"], bool):
        return Parsed(PARSE_FAILURE, error="correct_not_boolean")
    return Parsed("correct" if obj["correct"] else "incorrect", correct=obj["correct"])
