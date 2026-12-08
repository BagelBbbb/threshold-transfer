import json

import pytest

from ttransfer.config import DATASET_NAMES, load_config, resolve_paths
from ttransfer.data import prepare_dataset, write_primary_split
from ttransfer.demo import synthetic_prices
from ttransfer.pipeline import Context, all_questions, api_stage
from ttransfer.synthetic import MockTransport, make_raw_questions

FAKE_KEY = "sk-test-THISISAFAKEKEYFORLEAKAGECHECKS0123456789"


@pytest.fixture
def cfg():
    c = load_config()
    c["sampling"]["n_per_dataset"] = 40
    c["splits"].update(n_calibration=12, n_test=28, n_repeats=3)
    c["bootstrap"]["n_resamples"] = 100
    c["audit"]["n_per_dataset"] = 5
    return c


@pytest.fixture
def paths(cfg, tmp_path):
    return resolve_paths(cfg, "synthetic", tmp_path / "data", tmp_path / "cache", tmp_path / "out")


@pytest.fixture
def ctx(cfg, paths):
    for ds in DATASET_NAMES:
        prepare_dataset(cfg, ds, make_raw_questions(ds, 60), {"source": "SYNTHETIC", "synthetic": True}, paths.data_dir)
    write_primary_split(cfg, paths.data_dir)
    return Context.create(cfg, paths, fsync=False)


@pytest.fixture
def prices_path(cfg, tmp_path):
    p = tmp_path / "prices.json"
    p.write_text(json.dumps(synthetic_prices(cfg)))
    return p


@pytest.fixture
def run_api(ctx, prices_path):
    """Run an API stage against a MockTransport (never the network)."""
    def _run(stage, transport=None, questions=None, max_requests=10 ** 6, max_usd=10 ** 6, **kw):
        transport = transport or MockTransport(ctx.questions())
        qs = questions if questions is not None else all_questions(ctx)
        return api_stage(ctx, stage, qs, transport=transport, confirm=True, max_requests=max_requests,
                         max_usd=max_usd, prices_path=prices_path, sleep=lambda s: None, log=lambda *_: None, **kw), transport
    return _run
