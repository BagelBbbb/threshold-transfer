"""Request and spend caps with conservative per-request cost projections.

Prices come only from config/prices.json, filled in by hand with a source and date.
"""

import json
from pathlib import Path

from .config import DEFAULT_PRICES

# Upper bound on prompt tokens: byte-level BPE tokens cover at least one UTF-8 byte each, so a
# message's content tokens <= its byte length. Chat-format and response_format overheads are not
# published per model, so a generous fixed allowance is added (an assumption, see README).
PER_MESSAGE_OVERHEAD_TOKENS = 16
PER_REQUEST_OVERHEAD_TOKENS = 64


class PricesMissing(RuntimeError):
    pass


class BudgetExceeded(RuntimeError):
    pass


def load_prices(models, path=None) -> dict:
    path = Path(path or DEFAULT_PRICES)
    raw = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    prices, problems = {}, []
    for m in models:
        p = raw.get(m) or {}
        for field in ("input_usd_per_1m_tokens", "output_usd_per_1m_tokens"):
            v = p.get(field)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
                problems.append(f"{m}.{field}")
        for field in ("source", "retrieved_on"):
            if not isinstance(p.get(field), str) or not p.get(field).strip():
                problems.append(f"{m}.{field}")
        prices[m] = p
    if problems:
        raise PricesMissing(f"price config incomplete in {path}: {', '.join(problems)}")
    return prices


def prompt_tokens_upper(payload: dict) -> int:
    total = PER_REQUEST_OVERHEAD_TOKENS
    for msg in payload["messages"]:
        total += len(msg["content"].encode("utf-8")) + PER_MESSAGE_OVERHEAD_TOKENS
    return total


def request_cost_upper(payload: dict, prices: dict) -> float:
    p = prices[payload["model"]]
    return (prompt_tokens_upper(payload) * p["input_usd_per_1m_tokens"]
            + payload["max_completion_tokens"] * p["output_usd_per_1m_tokens"]) / 1e6


def usage_cost(model: str, usage: dict, prices: dict):
    if not usage or not all(isinstance(usage.get(k), int) for k in ("prompt_tokens", "completion_tokens")):
        return None
    p = prices[model]
    return (usage["prompt_tokens"] * p["input_usd_per_1m_tokens"] + usage["completion_tokens"] * p["output_usd_per_1m_tokens"]) / 1e6


class Budget:
    """Every attempt (including retries) counts toward ``max_requests``.

    Spend is tracked as measured cost when usage is reported, otherwise as the upper estimate.
    """

    def __init__(self, max_requests: int, max_usd: float, prices: dict, prior_requests: int = 0, prior_usd: float = 0.0):
        if max_requests is None or max_usd is None:
            raise ValueError("max_requests and max_usd are required")
        self.max_requests = int(max_requests)
        self.max_usd = float(max_usd)
        self.prices = prices
        self.requests_sent = int(prior_requests)
        self.spent_usd = float(prior_usd)

    def before_request(self, payload: dict) -> float:
        if self.requests_sent + 1 > self.max_requests:
            raise BudgetExceeded(f"request cap reached ({self.max_requests})")
        upper = request_cost_upper(payload, self.prices)
        if self.spent_usd + upper > self.max_usd:
            raise BudgetExceeded(f"projected spend {self.spent_usd + upper:.6f} USD exceeds cap {self.max_usd} USD")
        return upper

    def after_attempt(self, payload: dict, usage):
        self.requests_sent += 1
        cost = usage_cost(payload["model"], usage, self.prices)
        self.spent_usd += cost if cost is not None else request_cost_upper(payload, self.prices)

    def summary(self) -> dict:
        return {"requests_sent": self.requests_sent, "max_requests": self.max_requests,
                "spent_usd_upper_or_measured": round(self.spent_usd, 6), "max_usd": self.max_usd}


COMPLETION_STAGES = ("main", "sample", "judge")


def prior_usage(attempt_records, prices) -> dict:
    """Completion attempts already logged (any outcome) and their measured or upper-estimate cost.

    Used for cumulative caps that hold across resumed runs and across the generate/judge commands.
    Model-access checks are not completion requests and are excluded.
    """
    n, usd = 0, 0.0
    for r in attempt_records:
        if r.get("stage") not in COMPLETION_STAGES:
            continue
        n += 1
        payload = r.get("request_params") or {}
        cost = usage_cost(payload.get("model"), r.get("usage"), prices) if payload.get("model") in prices else None
        if cost is None:
            cost = request_cost_upper(payload, prices) if payload.get("model") in prices else 0.0
        usd += cost
    return {"requests": n, "usd": usd}
