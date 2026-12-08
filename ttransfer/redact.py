"""Credential redaction applied to every line written to logs, caches, and exports."""

import os
import re

REDACTED = "[REDACTED]"
_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9_\-\.=]+"),
]


def redact(text: str) -> str:
    key = os.environ.get("OPENAI_API_KEY")
    if key and len(key) >= 8:
        text = text.replace(key, REDACTED)
    for pattern in _PATTERNS:
        text = pattern.sub(REDACTED, text)
    return text


_KEPT_HEADERS = ("x-request-id", "openai-model", "openai-processing-ms", "openai-version")


def safe_headers(headers: dict) -> dict:
    """Allowlist of provenance headers; everything else (including any credential header) is dropped."""
    return {k.lower(): v for k, v in headers.items() if k.lower() in _KEPT_HEADERS}
