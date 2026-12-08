"""Cost projections: an upper bound from the actual prompts before any paid call, and a post-pilot
estimate from measured token usage."""

from .budget import prompt_tokens_upper, request_cost_upper, usage_cost


def estimate_full_run(attempt_records, cfg, prices, n_questions: int = 2000) -> dict:
    stages = {"main": cfg["models"]["answer"], "sample": cfg["models"]["answer"], "judge": cfg["models"]["judge"]}
    planned = {"main": n_questions, "sample": n_questions * cfg["generation"]["samples"]["n_samples"],
               "judge": n_questions}  # judge: upper bound, abstentions are not judged
    out = {"label": "ESTIMATE from pilot token usage; not a quote", "n_questions": n_questions, "stages": {}, "unknown_usage_attempts": []}
    total = 0.0
    for stage, model in stages.items():
        att = [r for r in attempt_records if r.get("stage") == stage]
        if not att:
            out["stages"][stage] = {"status": "no pilot attempts; usage unknown"}
            total = None
            continue
        measured = [r for r in att if isinstance(r.get("usage"), dict) and isinstance(r["usage"].get("prompt_tokens"), int)]
        out["unknown_usage_attempts"] += [{"stage": stage, "request_id": r.get("request_id"), "status": r.get("status")}
                                          for r in att if r not in measured]
        successes = sum(r.get("outcome") == "success" for r in att)
        attempts_per_success = len(att) / successes if successes else None
        costs = [usage_cost(model, r["usage"], prices) for r in measured]
        mean_cost = sum(costs) / len(costs) if costs else None
        est = mean_cost * attempts_per_success * planned[stage] if mean_cost is not None and attempts_per_success else None
        out["stages"][stage] = {"model": model, "pilot_attempts": len(att), "with_usage": len(measured),
                                "attempts_per_success": attempts_per_success, "mean_usd_per_attempt": mean_cost,
                                "planned_requests": planned[stage], "estimated_usd": est,
                                "max_prompt_tokens_seen": max((r["usage"]["prompt_tokens"] for r in measured), default=None),
                                "max_completion_tokens_seen": max((r["usage"].get("completion_tokens") or 0 for r in measured), default=None)}
        if est is None:
            total = None
        elif total is not None:
            total += est
    out["estimated_total_usd"] = total
    return out


def upper_cost_plan(cfg, prompts, questions, prices) -> dict:
    """Upper-bound USD for 1 main answer + n samples + 1 judge call per question, without retries.

    Uses the real rendered prompts and the configured output limits with the same conservative token
    bound as the runtime budget check. The judge prompt is rendered without the answer; the answer adds
    at most the main call's ``max_completion_tokens`` tokens, since it is that call's output.
    Judge calls are counted for every question (abstentions are not judged, so this is an upper bound).
    """
    from .generation import judge_payload, main_payload, sample_payload

    n_samples = cfg["generation"]["samples"]["n_samples"]
    answer_tokens_max = cfg["generation"]["main"]["max_completion_tokens"]
    usd = {"main": 0.0, "sample": 0.0, "judge": 0.0}
    for q in questions:
        usd["main"] += request_cost_upper(main_payload(cfg, prompts, q), prices)
        usd["sample"] += n_samples * request_cost_upper(sample_payload(cfg, prompts, q), prices)
        j = judge_payload(cfg, prompts, q, "")
        pj = prices[j["model"]]
        usd["judge"] += ((prompt_tokens_upper(j) + answer_tokens_max) * pj["input_usd_per_1m_tokens"]
                         + j["max_completion_tokens"] * pj["output_usd_per_1m_tokens"]) / 1e6
    n = len(questions)
    return {"questions": n,
            "requests": {"main": n, "sample": n * n_samples, "judge (upper)": n, "total": n * (2 + n_samples)},
            "usd_upper": usd, "total_usd_upper": sum(usd.values())}
