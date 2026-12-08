import json

import pytest

from ttransfer.budget import request_cost_upper
from ttransfer.config import DATASET_NAMES, apply_profile, load_config, resolve_paths
from ttransfer.costs import upper_cost_plan
from ttransfer.data import DataError, derive_subset, load_primary_split, load_questions, prepare_dataset, sample_questions, write_primary_split
from ttransfer.demo import synthetic_prices
from ttransfer.generation import judge_payload
from ttransfer.pipeline import Context, paid_call_count
from ttransfer.prompts import load_prompts
from ttransfer.store import Stores
from ttransfer.synthetic import make_raw_questions


def test_budget_profiles_override_sizes_only():
    base = load_config()
    b200, b100 = apply_profile(base, "budget200"), apply_profile(base, "budget100")
    assert (b200["sampling"]["n_per_dataset"], b200["splits"]["n_calibration"], b200["splits"]["n_test"]) == (200, 60, 140)
    assert (b100["sampling"]["n_per_dataset"], b100["splits"]["n_calibration"], b100["splits"]["n_test"]) == (100, 30, 70)
    assert b200["sampling"]["seed"] == b100["sampling"]["seed"] == base["sampling"]["seed"]
    assert b200["generation"] == base["generation"] and b200["models"] == base["models"]
    assert base["sampling"]["n_per_dataset"] == 1000  # base config untouched
    with pytest.raises(ValueError):
        apply_profile(base, "nope")


@pytest.fixture
def b200(tmp_path):
    cfg = apply_profile(load_config(), "budget200")
    paths = resolve_paths(cfg, "budget200", tmp_path / "d200", tmp_path / "c200", tmp_path / "o200")
    raw = {ds: make_raw_questions(ds, 600) for ds in DATASET_NAMES}
    for ds in DATASET_NAMES:
        prepare_dataset(cfg, ds, raw[ds], {"source": "test", "synthetic": False, "revision": "abc"}, paths.data_dir)
    write_primary_split(cfg, paths.data_dir)
    return cfg, paths, raw


def test_derived_100_is_subset_of_200_and_equals_direct_sample(b200, tmp_path):
    cfg200, p200, raw = b200
    cfg100 = apply_profile(load_config(), "budget100")
    d100 = tmp_path / "d100"
    derive_subset(cfg200, p200.data_dir, cfg100, d100)
    q200, q100 = load_questions(cfg200, p200.data_dir), load_questions(cfg100, d100)
    split100 = load_primary_split(cfg100, d100)
    for ds in DATASET_NAMES:
        ids200, ids100 = {q["qid"] for q in q200[ds]}, [q["qid"] for q in q100[ds]]
        assert len(ids100) == 100 and set(ids100) <= ids200
        assert ids100 == [q["qid"] for q in sample_questions(raw[ds], 100, cfg100["sampling"]["seed"])]
        assert (len(split100[ds]["calibration"]), len(split100[ds]["test"])) == (30, 70)
        m = json.loads((d100 / ds / "manifest.json").read_text())
        assert m["source_split_size"] == 600 and m["revision"] == "abc" and m["derived_from"]["n_sampled"] == 200
    assert (len(load_primary_split(cfg200, p200.data_dir)["nq_open"]["test"])) == 140
    with pytest.raises(DataError, match="frozen"):
        derive_subset(cfg200, p200.data_dir, cfg100, d100)


def test_paid_call_guard(b200):
    cfg, paths, _ = b200
    stores = Stores(paths.cache_dir)
    assert paid_call_count(stores) == 0
    stores.attempts.append({"key": "a1", "stage": "model_check"})
    assert paid_call_count(stores) == 0  # access checks are not paid completions
    stores.attempts.append({"key": "a2", "stage": "main"})
    assert paid_call_count(Stores(paths.cache_dir)) == 1


def test_upper_cost_plan_bounds_runtime_checks(b200):
    cfg, paths, _ = b200
    prompts = load_prompts(cfg)
    prices = synthetic_prices(cfg)
    qs = [q for qs in load_questions(cfg, paths.data_dir).values() for q in qs]
    plan = upper_cost_plan(cfg, prompts, qs, prices)
    assert plan["questions"] == 400 and plan["requests"]["total"] == 400 * 12
    half = upper_cost_plan(cfg, prompts, qs[:200], prices)
    assert half["total_usd_upper"] < plan["total_usd_upper"]
    q = qs[0]
    answer_100_bytes = "x" * cfg["generation"]["main"]["max_completion_tokens"]
    one = upper_cost_plan(cfg, prompts, [q], prices)
    assert one["usd_upper"]["judge"] >= request_cost_upper(judge_payload(cfg, prompts, q, answer_100_bytes), prices) - 1e-12
    assert one["usd_upper"]["judge"] >= request_cost_upper(judge_payload(cfg, prompts, q, "Paris"), prices)


def test_cli_derive_sample_refuses_after_paid_calls(b200, tmp_path, monkeypatch):
    from ttransfer import cli
    cfg, paths, _ = b200
    base = load_config()
    base["profiles"]["budget200"].update(data_dir=str(paths.data_dir), cache_dir=str(paths.cache_dir))
    base["profiles"]["budget100"].update(data_dir=str(tmp_path / "d100"), cache_dir=str(tmp_path / "c100"))
    cfg_file = tmp_path / "cfg.json"
    cfg_file.write_text(json.dumps(base))
    Stores(paths.cache_dir).attempts.append({"key": "x", "stage": "sample"})
    with pytest.raises(SystemExit, match="refusing"):
        cli.main(["derive-sample", "--config", str(cfg_file), "--from-profile", "budget200", "--profile", "budget100"])
    assert not (tmp_path / "d100").exists()
