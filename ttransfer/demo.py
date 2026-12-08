"""End-to-end SYNTHETIC run (mock API, stub NLI). Outputs go to the synthetic profile only."""

import json
import tempfile
from pathlib import Path

from .config import DATASET_NAMES
from .data import prepare_dataset, write_primary_split
from .nli import StubNLI
from .pipeline import Context, all_questions, analyze, api_stage, nli_stage
from .synthetic import SYNTHETIC_BANNER, MockTransport, make_raw_questions


def synthetic_prices(cfg):
    return {m: {"input_usd_per_1m_tokens": 1.0, "output_usd_per_1m_tokens": 1.0,
                "source": "SYNTHETIC placeholder for offline tests", "retrieved_on": "n/a"}
            for m in (cfg["models"]["answer"], cfg["models"]["judge"])}


def run_synthetic_demo(cfg, paths, n_per_dataset=None, fsync=False, log=print, transport_kwargs=None):
    ctx = run_synthetic_stages(cfg, paths, n_per_dataset, fsync, log, transport_kwargs)
    return ctx, analyze(ctx, StubNLI.backend_id, StubNLI.revision, log=log)


def run_synthetic_stages(cfg, paths, n_per_dataset=None, fsync=False, log=print, transport_kwargs=None):
    """Data, mock generation, mock judging, stub NLI (cached). Writes no analysis outputs."""
    if paths.profile != "synthetic":
        raise ValueError("synthetic demo must use the synthetic profile")
    cfg = json.loads(json.dumps(cfg))
    if n_per_dataset:
        cfg["sampling"]["n_per_dataset"] = n_per_dataset
    n = cfg["sampling"]["n_per_dataset"]
    if n != cfg["splits"]["n_calibration"] + cfg["splits"]["n_test"]:
        n_cal = round(n * 0.3)
        cfg["splits"].update(n_calibration=n_cal, n_test=n - n_cal)
    for ds in DATASET_NAMES:
        raw = make_raw_questions(ds, n + 50)
        prepare_dataset(cfg, ds, raw, {"source": SYNTHETIC_BANNER, "hf_id": None, "hf_config": None, "revision": None,
                                       "source_split": "synthetic", "synthetic": True}, paths.data_dir)
    write_primary_split(cfg, paths.data_dir)
    ctx = Context.create(cfg, paths, fsync=fsync)
    transport = MockTransport(ctx.questions(), **(transport_kwargs or {}))
    with tempfile.TemporaryDirectory() as td:
        prices_path = Path(td) / "prices.json"
        prices_path.write_text(json.dumps(synthetic_prices(cfg)))
        qs = all_questions(ctx)
        for stage in ("generate", "judge"):
            res = api_stage(ctx, stage, qs, transport=transport, confirm=True, max_requests=10 ** 7, max_usd=10 ** 6,
                            prices_path=prices_path, sleep=lambda s: None, log=lambda *_: None)
            log(f"[SYNTHETIC] {stage}: {res}")
    log(f"[SYNTHETIC] nli: {nli_stage(ctx, StubNLI(), log=lambda *_: None)}")
    return ctx
