"""Stable hashing helpers. All hashes are SHA-256 over canonical JSON / UTF-8 text."""

import hashlib
import json


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def stable_hash(obj) -> str:
    return sha256_text(canonical_json(obj))


def hash_rank(seed, item_id: str) -> str:
    """Seeded, platform- and library-version-independent ordering key."""
    return sha256_text(f"{seed}:{item_id}")
