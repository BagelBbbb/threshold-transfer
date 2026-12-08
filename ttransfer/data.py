"""Dataset loading, deterministic sampling, and calibration/test splits.

Sampling and splitting order questions by SHA-256(seed:qid), which is independent of platform and
library versions. Real downloads live in ``download_dataset`` and need ``requirements-data.txt``.
"""

import json
from collections import Counter
from pathlib import Path

from .hashing import hash_rank, sha256_text, sha256_bytes
from .store import write_json, write_jsonl, read_jsonl


class DataError(ValueError):
    pass


def _dedup(items):
    seen, out = set(), []
    for x in items:
        if isinstance(x, str) and x.strip() and x not in seen:
            seen.add(x)
            out.append(x)
    return out


def normalize_nq_open(rows, source_split: str):
    """NQ-Open rows have no ID field; the stable ID combines the row index and a question hash."""
    out = []
    for i, row in enumerate(rows):
        q = row["question"]
        out.append({
            "qid": f"nq_open-{source_split}-{i:05d}-{sha256_text(q)[:8]}",
            "source_index": i,
            "question": q,
            "reference_answers": _dedup(list(row["answer"])),
            "answer_fields": {"answer": list(row["answer"])},
        })
    return out


def normalize_trivia_qa(rows, source_split: str):
    """Follows the authors' TruthTorchLM loader: references are the ``answer.aliases`` list."""
    out = []
    for i, row in enumerate(rows):
        ans = row["answer"]
        out.append({
            "qid": f"trivia_qa-{row['question_id']}",
            "source_index": i,
            "question": row["question"],
            "reference_answers": _dedup(list(ans["aliases"]) or [ans.get("value")]),
            "answer_fields": {k: ans.get(k) for k in ("value", "aliases", "normalized_value", "normalized_aliases")},
        })
    return out


NORMALIZERS = {"nq_open": normalize_nq_open, "trivia_qa": normalize_trivia_qa}


def drop_identical_duplicates(records):
    """Keep one row per qid when its repeats are identical in question and answer fields.

    TriviaQA ``rc.nocontext`` repeats a question once per evidence source; with the evidence removed,
    the repeats are copies. A qid whose repeats differ in content is excluded entirely (no version is
    picked). Returns (records, identical rows dropped, excluded conflicting qids).
    """
    groups = {}
    for r in records:
        groups.setdefault(r["qid"], []).append(r)
    content = lambda r: (r["question"], r["reference_answers"], r["answer_fields"])
    conflicting = sorted(q for q, rs in groups.items() if any(content(r) != content(rs[0]) for r in rs[1:]))
    out = [rs[0] for q, rs in groups.items() if q not in conflicting]
    dropped = sum(len(rs) - 1 for q, rs in groups.items() if q not in conflicting)
    return out, dropped, conflicting


def check_unique_ids(records):
    dups = [q for q, c in Counter(r["qid"] for r in records).items() if c > 1]
    if dups:
        raise DataError(f"duplicate question IDs: {dups[:5]} (total {len(dups)})")


def sample_questions(records, n: int, seed):
    check_unique_ids(records)
    usable = [r for r in records if r["reference_answers"]]
    if len(usable) < n:
        raise DataError(f"only {len(usable)} usable questions, need {n}")
    ranked = sorted(usable, key=lambda r: hash_rank(f"sample:{seed}", r["qid"]))
    return sorted(ranked[:n], key=lambda r: r["qid"])


def make_split(qids, n_cal: int, n_test: int, seed) -> dict:
    qids = list(qids)
    if len(set(qids)) != len(qids):
        raise DataError("duplicate question IDs in split input")
    if len(qids) != n_cal + n_test:
        raise DataError(f"need {n_cal + n_test} questions, got {len(qids)}")
    ranked = sorted(qids, key=lambda q: hash_rank(f"split:{seed}", q))
    return {"seed": seed, "calibration": sorted(ranked[:n_cal]), "test": sorted(ranked[n_cal:])}


def validate_split(qids, split, n_cal: int, n_test: int):
    cal, test = split["calibration"], split["test"]
    if len(set(cal)) != len(cal) or len(set(test)) != len(test):
        raise DataError("duplicate IDs inside a split")
    if set(cal) & set(test):
        raise DataError("calibration/test overlap")
    if set(cal) | set(test) != set(qids):
        raise DataError("split does not cover exactly the sampled questions")
    if (len(cal), len(test)) != (n_cal, n_test):
        raise DataError(f"split sizes {len(cal)}/{len(test)} != {n_cal}/{n_test}")


def split_for_seed(cfg, questions_by_ds: dict, seed) -> dict:
    s = cfg["splits"]
    out = {}
    for ds, qs in questions_by_ds.items():
        qids = [q["qid"] for q in qs]
        out[ds] = make_split(qids, s["n_calibration"], s["n_test"], seed)
        validate_split(qids, out[ds], s["n_calibration"], s["n_test"])
    return out


def prepare_dataset(cfg, name: str, normalized_records, provenance: dict, data_dir, source_split_size=None):
    """Sample, write questions.jsonl and a manifest under data_dir/name/."""
    n = cfg["sampling"]["n_per_dataset"]
    seed = cfg["sampling"]["seed"]
    sampled = sample_questions(normalized_records, n, seed)
    for r in sampled:
        r["dataset"] = name
    out_dir = Path(data_dir) / name
    write_jsonl(out_dir / "questions.jsonl", sampled)
    manifest = dict(provenance)
    manifest.update({
        "dataset": name,
        "source_split_size": len(normalized_records) if source_split_size is None else source_split_size,
        "sampling_seed": seed,
        "sampling_method": "sort by sha256('sample:<seed>:<qid>'), take first n; questions without references excluded",
        "n_sampled": len(sampled),
        "questions_file": f"{name}/questions.jsonl",
        "questions_sha256": sha256_bytes((out_dir / "questions.jsonl").read_bytes()),
    })
    write_json(out_dir / "manifest.json", manifest)
    return sampled, manifest


def write_primary_split(cfg, data_dir) -> dict:
    qs = load_questions(cfg, data_dir)
    split = split_for_seed(cfg, qs, cfg["splits"]["primary_seed"])
    write_json(Path(data_dir) / "splits" / "primary.json", split)
    return split


def load_questions(cfg, data_dir) -> dict:
    from .config import DATASET_NAMES
    out = {}
    for ds in DATASET_NAMES:
        path = Path(data_dir) / ds / "questions.jsonl"
        if not path.exists():
            raise DataError(f"missing {path}; run download-data (real) or synthetic-demo first")
        recs = read_jsonl(path)
        check_unique_ids(recs)
        out[ds] = recs
    return out


def load_primary_split(cfg, data_dir) -> dict:
    path = Path(data_dir) / "splits" / "primary.json"
    split = json.loads(path.read_text(encoding="utf-8"))
    qs = load_questions(cfg, data_dir)
    s = cfg["splits"]
    for ds in qs:
        validate_split([q["qid"] for q in qs[ds]], split[ds], s["n_calibration"], s["n_test"])
    return split


def download_dataset(cfg, name: str, data_dir, revision=None):
    """REAL DOWNLOAD (network). Resolves the dataset repo revision to a commit SHA and records it."""
    from datasets import load_dataset  # lazy: only needed for real downloads
    from huggingface_hub import HfApi

    spec = cfg["datasets"][name]
    info = HfApi().dataset_info(spec["hf_id"], revision=revision)
    rows = load_dataset(spec["hf_id"], spec["hf_config"], split=spec["source_split"], revision=info.sha)
    normalized, n_dropped, conflicting = drop_identical_duplicates(NORMALIZERS[name](rows, spec["source_split"]))
    provenance = {
        "source_rows": len(rows),
        "identical_duplicate_rows_dropped": n_dropped,
        "conflicting_duplicate_qids_excluded": conflicting,
        "source": f"https://huggingface.co/datasets/{spec['hf_id']}",
        "hf_id": spec["hf_id"],
        "hf_config": spec["hf_config"],
        "revision": info.sha,
        "requested_revision": revision,
        "source_split": spec["source_split"],
        "synthetic": False,
    }
    return prepare_dataset(cfg, name, normalized, provenance, data_dir)


def derive_subset(src_cfg, src_data_dir, dst_cfg, dst_data_dir) -> dict:
    """Offline: take a smaller sample from an existing one with the same seed (no download).

    Sampling keeps the first n questions of one fixed hash ranking, so the result equals sampling n
    directly from the source split and is a subset of the larger sample. A new primary split is drawn
    with the destination's split sizes.
    """
    from .config import DATASET_NAMES
    src_data_dir, dst_data_dir = Path(src_data_dir), Path(dst_data_dir)
    if (dst_data_dir / "splits" / "primary.json").exists():
        raise DataError(f"{dst_data_dir} already has a primary split; refusing to overwrite a frozen selection")
    if src_cfg["sampling"]["seed"] != dst_cfg["sampling"]["seed"]:
        raise DataError("source and destination sampling seeds differ")
    out = {}
    for ds in DATASET_NAMES:
        src_manifest = json.loads((src_data_dir / ds / "manifest.json").read_text(encoding="utf-8"))
        records = read_jsonl(src_data_dir / ds / "questions.jsonl")
        if len(records) < dst_cfg["sampling"]["n_per_dataset"]:
            raise DataError(f"{ds}: source sample has only {len(records)} questions")
        provenance = {k: src_manifest.get(k) for k in ("source", "hf_id", "hf_config", "revision", "requested_revision",
                                                        "source_split", "synthetic")}
        provenance["derived_from"] = {"data_dir": src_data_dir.name, "n_sampled": src_manifest["n_sampled"],
                                      "questions_sha256": src_manifest["questions_sha256"]}
        _, out[ds] = prepare_dataset(dst_cfg, ds, records, provenance, dst_data_dir,
                                     source_split_size=src_manifest["source_split_size"])
    write_primary_split(dst_cfg, dst_data_dir)
    return out
