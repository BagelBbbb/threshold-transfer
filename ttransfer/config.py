"""Experiment configuration and path resolution."""

import copy
import json
import os
from dataclasses import dataclass
from pathlib import Path

from . import PROJECT_ROOT

DEFAULT_CONFIG = PROJECT_ROOT / "config" / "experiment.json"
DEFAULT_PRICES = PROJECT_ROOT / "config" / "prices.json"
DATASET_NAMES = ("nq_open", "trivia_qa")


@dataclass
class Paths:
    profile: str
    data_dir: Path
    cache_dir: Path
    outputs_dir: Path


def load_config(path=None) -> dict:
    with open(path or DEFAULT_CONFIG, "r", encoding="utf-8") as f:
        return json.load(f)


def apply_profile(cfg: dict, profile: str) -> dict:
    """Copy of cfg with the profile's ``overrides`` (e.g. sample and split sizes) merged into each section."""
    if profile not in cfg["profiles"]:
        raise ValueError(f"unknown profile {profile!r}; available: {sorted(cfg['profiles'])}")
    out = copy.deepcopy(cfg)
    for section, values in cfg["profiles"][profile].get("overrides", {}).items():
        out[section].update(values)
    return out


def resolve_paths(cfg: dict, profile: str = "real", data_dir=None, cache_dir=None, outputs_dir=None) -> Paths:
    if profile not in cfg["profiles"]:
        raise ValueError(f"unknown profile {profile!r}; available: {sorted(cfg['profiles'])}")
    prof = cfg["profiles"][profile]

    def pick(override, env, default):
        value = override or os.environ.get(env) or default
        p = Path(value)
        return p if p.is_absolute() else PROJECT_ROOT / p

    return Paths(
        profile=profile,
        data_dir=pick(data_dir, "TT_DATA_DIR", prof["data_dir"]),
        cache_dir=pick(cache_dir, "TT_CACHE_DIR", prof["cache_dir"]),
        outputs_dir=pick(outputs_dir, "TT_OUTPUTS_DIR", prof["outputs_dir"]),
    )
