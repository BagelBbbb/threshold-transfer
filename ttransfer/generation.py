"""Request construction, cache keys, and execution for main answers, entropy samples, and judging.

Cache keys combine stage, question ID, sample index, model snapshot, prompt hash, and a hash of the
full request payload. Judge keys also include the upstream main-answer key and answer text, so a
changed judge prompt invalidates only judge records while generated answers stay cached.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

from .hashing import stable_hash
from .parsing import ABSTAINED, OK, PARSE_FAILURE, parse_judge, parse_main, parse_sample
from .prompts import messages_sha256

REQUEST_FAILURE = "request_failure"
MISSING = "missing"
CORRECT, INCORRECT = "correct", "incorrect"


def _payload(cfg, role, messages, params):
    model = cfg["models"][role]
    if is_local(cfg):
        from .local import local_payload
        return local_payload(cfg, role, model, messages, params)
    return {"model": model, "messages": messages, "temperature": params["temperature"],
            "max_completion_tokens": params["max_completion_tokens"], "response_format": {"type": "json_object"}}


def is_local(cfg) -> bool:
    return cfg.get("inference", {}).get("backend", "openai") == "local"


def main_payload(cfg, prompts, question: dict) -> dict:
    msgs = prompts["main"].render_messages(question=question["question"])
    return _payload(cfg, "answer", msgs, cfg["generation"]["main"])


def sample_payload(cfg, prompts, question: dict) -> dict:
    msgs = prompts["sample"].render_messages(question=question["question"])
    return _payload(cfg, "answer", msgs, cfg["generation"]["samples"])


def format_references(refs) -> str:
    return "\n".join(f"- {r}" for r in refs)


def judge_payload(cfg, prompts, question: dict, answer: str) -> dict:
    """Only the question, the main answer, and the reference answers enter the judge request."""
    msgs = prompts["judge"].render_messages(question=question["question"], answer=answer,
                                            references=format_references(question["reference_answers"]))
    return _payload(cfg, "judge", msgs, cfg["generation"]["judge"])


def cache_key(stage, qid, sample_index, payload, template, upstream=None) -> str:
    return stable_hash({"stage": stage, "qid": qid, "sample_index": sample_index, "model": payload["model"],
                        "prompt_name": template.name, "prompt_sha256": template.sha256,
                        "request_sha256": stable_hash(payload), "upstream": upstream})


@dataclass
class Job:
    stage: str  # main | sample | judge
    question: dict
    sample_index: Optional[int]
    payload: dict
    key: str
    template: object
    upstream: Optional[dict] = None


def main_job(cfg, prompts, q) -> Job:
    p = main_payload(cfg, prompts, q)
    return Job("main", q, None, p, cache_key("main", q["qid"], None, p, prompts["main"]), prompts["main"])


def sample_jobs(cfg, prompts, q):
    p = sample_payload(cfg, prompts, q)
    return [Job("sample", q, i, p, cache_key("sample", q["qid"], i, p, prompts["sample"]), prompts["sample"])
            for i in range(cfg["generation"]["samples"]["n_samples"])]


def judge_job(cfg, prompts, q, main_record) -> Optional[Job]:
    if main_record is None or main_record["status"] != OK:
        return None  # abstentions and failures are never sent to the judge
    p = judge_payload(cfg, prompts, q, main_record["answer"])
    upstream = {"main_key": main_record["key"], "main_answer": main_record["answer"]}
    return Job("judge", q, None, p, cache_key("judge", q["qid"], None, p, prompts["judge"], upstream), prompts["judge"], upstream)


def store_for(stores, stage):
    return {"main": stores.main, "sample": stores.samples, "judge": stores.judge}[stage]


def is_done(record) -> bool:
    """Valid cached result: any completed response (including parse failures). Request failures are retried."""
    return record is not None and record["status"] != REQUEST_FAILURE


def main_record_for(cfg, prompts, stores, q):
    return stores.main.get(main_job(cfg, prompts, q).key)


def plan_generation(cfg, prompts, stores, questions):
    jobs = []
    for q in questions:
        for job in [main_job(cfg, prompts, q)] + sample_jobs(cfg, prompts, q):
            if not is_done(store_for(stores, job.stage).get(job.key)):
                jobs.append(job)
    return jobs


def plan_judging(cfg, prompts, stores, questions):
    jobs = []
    for q in questions:
        job = judge_job(cfg, prompts, q, main_record_for(cfg, prompts, stores, q))
        if job is not None and not is_done(stores.judge.get(job.key)):
            jobs.append(job)
    return jobs


def _parse(stage, content):
    return {"main": parse_main, "sample": parse_sample, "judge": parse_judge}[stage](content)


def run_job(job: Job, client, stores) -> dict:
    result = client.chat(stage=job.stage, cache_key=job.key, payload=job.payload)
    return store_result(job, result, stores)


def store_result(job: Job, result, stores, extra=None) -> dict:
    """Parse one completion (a CallResult from the API or the local backend) and append its record."""
    rec = {
        "key": job.key, "stage": job.stage, "qid": job.question["qid"], "dataset": job.question.get("dataset"),
        "sample_index": job.sample_index, "model": job.payload["model"],
        "prompt_name": job.template.name, "prompt_sha256": job.template.sha256,
        "rendered_prompt": job.payload["messages"], "rendered_prompt_sha256": messages_sha256(job.payload["messages"]),
        "request_params": job.payload, "request_sha256": stable_hash(job.payload), "upstream": job.upstream,
        "request_id": result.request_id, "system_fingerprint": result.system_fingerprint, "usage": result.usage,
        "finish_reason": result.finish_reason, "attempts": result.attempts, "raw_content": result.content,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "answer": None, "confidence": None, "correct": None, "parse_error": None,
    }
    if not result.ok:
        rec.update(status=REQUEST_FAILURE, error=result.error)
    else:
        parsed = _parse(job.stage, result.content)
        rec.update(status=parsed.status, answer=parsed.answer, confidence=parsed.confidence,
                   correct=parsed.correct, parse_error=parsed.error, error=None)
    rec.update(extra or {})
    store_for(stores, job.stage).append(rec)
    return rec


def run_jobs(jobs, client, stores, progress=None):
    done = []
    for i, job in enumerate(jobs):
        done.append(run_job(job, client, stores))
        if progress:
            progress(i + 1, len(jobs), job)
    return done


