"""OpenAI Chat Completions access with per-attempt logging, retries, and budget checks.

The API key is read from ``OPENAI_API_KEY`` only, at send time, and only placed in the outgoing
request header. Logs keep the JSON payload, an allowlist of response headers, and the raw body.
"""

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from .budget import Budget
from .hashing import stable_hash
from .redact import safe_headers

RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}


class MissingCredentials(RuntimeError):
    pass


class ModelUnavailable(RuntimeError):
    pass


@dataclass
class TransportResponse:
    status: Optional[int]
    headers: dict = field(default_factory=dict)
    body: Optional[str] = None
    error: Optional[str] = None


class UrllibTransport:
    """Real HTTPS transport. Never used in tests (sockets are disabled there)."""

    def __init__(self, base_url: str, timeout_s: float):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def _key(self) -> str:
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise MissingCredentials("OPENAI_API_KEY is not set")
        return key

    def _send(self, req) -> TransportResponse:
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                return TransportResponse(resp.status, dict(resp.headers), resp.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as e:
            return TransportResponse(e.code, dict(e.headers or {}), e.read().decode("utf-8", "replace"), f"HTTPError {e.code}")
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            return TransportResponse(None, {}, None, f"{type(e).__name__}: {e}")

    def post_json(self, path: str, payload: dict) -> TransportResponse:
        req = urllib.request.Request(
            self.base_url + path, data=json.dumps(payload).encode("utf-8"), method="POST",
            headers={"Authorization": f"Bearer {self._key()}", "Content-Type": "application/json"})
        return self._send(req)

    def get(self, path: str) -> TransportResponse:
        req = urllib.request.Request(self.base_url + path, method="GET", headers={"Authorization": f"Bearer {self._key()}"})
        return self._send(req)


@dataclass
class CallResult:
    ok: bool
    content: Optional[str] = None
    raw_response: Optional[str] = None
    request_id: Optional[str] = None
    usage: Optional[dict] = None
    system_fingerprint: Optional[str] = None
    finish_reason: Optional[str] = None
    attempts: int = 0
    error: Optional[str] = None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ApiClient:
    def __init__(self, transport, attempts_store, budget: Budget, max_attempts: int = 4,
                 backoff_base_s: float = 2.0, sleep=time.sleep):
        self.transport = transport
        self.log = attempts_store
        self.budget = budget
        self.max_attempts = max_attempts
        self.backoff_base_s = backoff_base_s
        self.sleep = sleep
        self.models_checked = False

    def _log(self, **fields):
        fields["timestamp"] = _now()
        fields["key"] = stable_hash([fields.get("cache_key"), fields.get("stage"), fields.get("attempt"), fields["timestamp"]])
        self.log.append(fields)

    def check_models(self, models):
        """Stop before any completion request unless every model snapshot is accessible."""
        for m in models:
            resp = self.transport.get(f"/models/{m}")
            self._log(stage="model_check", cache_key=None, attempt=1, request_params={"model": m}, status=resp.status,
                      outcome="success" if resp.status == 200 else "failure", request_id=resp.headers.get("x-request-id"),
                      response_headers=safe_headers(resp.headers), raw_response=resp.body, usage=None,
                      system_fingerprint=None, error=resp.error)
            if resp.status != 200:
                raise ModelUnavailable(f"model {m} not accessible (status {resp.status}, {resp.error})")
        self.models_checked = True

    def chat(self, *, stage: str, cache_key: str, payload: dict) -> CallResult:
        if not self.models_checked:
            raise ModelUnavailable("check_models() must succeed before the first request")
        last = CallResult(ok=False)
        for attempt in range(1, self.max_attempts + 1):
            self.budget.before_request(payload)  # raises BudgetExceeded; nothing is sent
            resp = self.transport.post_json("/chat/completions", payload)
            body = None
            if resp.body is not None:
                try:
                    body = json.loads(resp.body)
                except json.JSONDecodeError:
                    body = None
            usage = body.get("usage") if isinstance(body, dict) else None
            fingerprint = body.get("system_fingerprint") if isinstance(body, dict) else None
            request_id = resp.headers.get("x-request-id") or resp.headers.get("X-Request-Id")
            content, finish, outcome, error = None, None, "failure", resp.error
            if resp.status == 200 and isinstance(body, dict) and body.get("choices"):
                msg = body["choices"][0].get("message") or {}
                content, finish, outcome = msg.get("content"), body["choices"][0].get("finish_reason"), "success"
            elif resp.status == 200:
                error = "malformed_response_body"
            self.budget.after_attempt(payload, usage)
            self._log(stage=stage, cache_key=cache_key, attempt=attempt, request_params=payload, status=resp.status,
                      outcome=outcome, request_id=request_id, response_headers=safe_headers(resp.headers),
                      raw_response=resp.body, usage=usage, system_fingerprint=fingerprint, error=error)
            last = CallResult(ok=outcome == "success", content=content, raw_response=resp.body, request_id=request_id,
                              usage=usage, system_fingerprint=fingerprint, finish_reason=finish, attempts=attempt, error=error)
            if last.ok:
                return last
            retryable = resp.status is None or resp.status in RETRYABLE_STATUS or (resp.status == 200)
            if not retryable or attempt == self.max_attempts:
                break
            self.sleep(self.backoff_base_s * 2 ** (attempt - 1))
        return last
