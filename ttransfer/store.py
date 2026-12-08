"""Portable append-only JSONL stores.

Each store lives at a path relative to the cache directory, so the whole cache directory can be
copied between machines. Records are keyed by ``key``; the last record for a key wins. A torn
final line (from an interrupted write) is ignored on load.
"""

import json
import os
from pathlib import Path

from .hashing import canonical_json
from .redact import redact

# Relative locations inside the cache directory. Kept separate so each stage can be copied alone.
MAIN_ANSWERS = "generations/main_answers.jsonl"
SAMPLE_ANSWERS = "generations/sample_answers.jsonl"
JUDGE = "judge/judge_labels.jsonl"
NLI_PAIRS = "nli/pair_predictions.jsonl"
CLUSTERS = "clusters/clusters.jsonl"
API_ATTEMPTS = "logs/api_attempts.jsonl"
LOCAL_RUNS = "logs/local_runs.jsonl"  # local backend: model, resolved revision, versions, GPU, Slurm job


class JsonlStore:
    def __init__(self, cache_dir, rel_path: str, fsync: bool = True):
        if Path(rel_path).is_absolute():
            raise ValueError("store paths must be relative to the cache directory")
        self.cache_dir = Path(cache_dir)
        self.rel_path = rel_path
        self.path = self.cache_dir / rel_path
        self.fsync = fsync
        self._index = None

    def _load(self):
        index = {}
        if self.path.exists():
            with open(self.path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # torn line from an interrupted write
                    if isinstance(rec, dict) and "key" in rec:
                        index[rec["key"]] = rec
        self._index = index

    @property
    def index(self) -> dict:
        if self._index is None:
            self._load()
        return self._index

    def get(self, key):
        return self.index.get(key)

    def __contains__(self, key):
        return key in self.index

    def records(self):
        return list(self.index.values())

    def append(self, record: dict):
        if "key" not in record:
            raise ValueError("record needs a 'key'")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = redact(canonical_json(record))
        prefix = ""
        if self.path.exists() and self.path.stat().st_size > 0:
            with open(self.path, "rb") as f:
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    prefix = "\n"  # terminate a torn line so the new record stays parseable
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(prefix + line + "\n")
            f.flush()
            if self.fsync:
                os.fsync(f.fileno())
        self.index[record["key"]] = json.loads(line)


class Stores:
    def __init__(self, cache_dir, fsync: bool = True):
        self.cache_dir = Path(cache_dir)
        self.main = JsonlStore(cache_dir, MAIN_ANSWERS, fsync)
        self.samples = JsonlStore(cache_dir, SAMPLE_ANSWERS, fsync)
        self.judge = JsonlStore(cache_dir, JUDGE, fsync)
        self.nli = JsonlStore(cache_dir, NLI_PAIRS, fsync)
        self.clusters = JsonlStore(cache_dir, CLUSTERS, fsync)
        self.attempts = JsonlStore(cache_dir, API_ATTEMPTS, fsync)
        self.local_runs = JsonlStore(cache_dir, LOCAL_RUNS, fsync)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(redact(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True)) + "\n", encoding="utf-8")


def write_text(path, text: str):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(redact(text), encoding="utf-8")


def read_jsonl(path):
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def write_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(redact(canonical_json(rec)) + "\n")
