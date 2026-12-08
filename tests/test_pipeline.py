import csv
import json

import pytest

from ttransfer.audit import agreement, export_worksheet
from ttransfer.cli import main as cli_main
from ttransfer.config import resolve_paths
from ttransfer.demo import run_synthetic_demo
from ttransfer.nli import StubNLI
from ttransfer.pipeline import IncompleteRecords, analyze, nli_stage
from ttransfer.synthetic import MockTransport


def test_end_to_end_synthetic_outputs_are_labeled(cfg, tmp_path):
    paths = resolve_paths(cfg, "synthetic", tmp_path / "d", tmp_path / "c", tmp_path / "o")
    ctx, res = run_synthetic_demo(cfg, paths, log=lambda *_: None)
    assert res["data_source"] == "SYNTHETIC"
    out = paths.outputs_dir / "analysis"
    assert "SYNTHETIC" in (out / "report.md").read_text().splitlines()[0]
    assert json.loads((out / "results.json").read_text())["banner"].startswith("SYNTHETIC")
    assert (out / "risk_diff_repeated_splits.png").stat().st_size > 0
    assert len(res["repeated_splits"]["repetitions"]) == cfg["splits"]["n_repeats"]
    assert {a["status"] for a in res["human_audit"].values()} == {"pending"}
    for sig in ("confidence", "semantic_entropy"):
        assert set(res["primary"]["result"][sig]["transfer"]) == {"nq_open->trivia_qa", "trivia_qa->nq_open"}


def test_synthetic_data_refused_under_real_profile(ctx, cfg, tmp_path):
    from ttransfer.pipeline import Context
    real = resolve_paths(cfg, "real", ctx.paths.data_dir, ctx.paths.cache_dir, ctx.paths.outputs_dir)
    with pytest.raises(RuntimeError, match="profile"):
        Context.create(cfg, real).is_synthetic()


def test_formal_analysis_requires_complete_records(ctx, run_api):
    q = ctx.questions()["nq_open"][0]
    t = MockTransport(ctx.questions(), content_overrides={q["question"]: "oops"})
    run_api("generate", transport=t)
    run_api("judge")
    nli_stage(ctx, StubNLI(), log=lambda *_: None)
    with pytest.raises(IncompleteRecords):
        analyze(ctx, StubNLI.backend_id, StubNLI.revision, log=lambda *_: None)
    res = analyze(ctx, StubNLI.backend_id, StubNLI.revision, allow_incomplete=True, log=lambda *_: None)
    assert "SYNTHETIC" in res["data_source"]
    assert res["status_counts"]["nq_open"]["main_status"]["parse_failure"] == 1


def test_human_audit_agreement_after_import(ctx, run_api):
    run_api("generate")
    run_api("judge")
    qs = ctx.questions()["nq_open"]
    path = ctx.paths.outputs_dir / "audit" / "nq_open_worksheet.csv"
    export_worksheet(ctx.cfg, ctx.prompts, ctx.stores, qs, path)
    assert agreement(ctx.cfg, ctx.prompts, ctx.stores, qs, None)["status"] == "pending"
    rows = list(csv.DictReader(open(path)))
    labels = ctx.paths.outputs_dir / "labels.csv"
    with open(labels, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["audit_item_id", "human_label"])
        for i, r in enumerate(rows):
            w.writerow([r["audit_item_id"], "correct" if i < len(rows) - 1 else ""])
    assert agreement(ctx.cfg, ctx.prompts, ctx.stores, qs, labels)["status"] == "pending"
    with open(labels, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["audit_item_id", "human_label"])
        for r in rows:
            w.writerow([r["audit_item_id"], "correct"])
    a = agreement(ctx.cfg, ctx.prompts, ctx.stores, qs, labels)
    judge_correct = sum(1 for r in ctx.stores.judge.records() if r["qid"] in {x["audit_item_id"] for x in rows} and r["status"] == "correct")
    assert a["status"] == "complete" and a["agreement_count"] == judge_correct and a["agreement_rate"] == judge_correct / len(rows)


def test_cli_dry_run_pilot_sends_nothing(ctx, monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    p = ctx.paths
    rc = cli_main(["pilot", "--profile", "synthetic", "--data-dir", str(p.data_dir), "--cache-dir", str(p.cache_dir),
                   "--outputs-dir", str(p.outputs_dir), "--n-per-dataset", "2"])
    assert rc == 0
    out = capsys.readouterr().out
    assert '"dry_run": true' in out and "real runs will refuse" in out


def test_cli_confirm_refuses_without_prices(ctx, monkeypatch):
    from ttransfer.budget import PricesMissing
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-fake-000000000")
    p = ctx.paths
    with pytest.raises(PricesMissing):
        cli_main(["pilot", "--profile", "synthetic", "--data-dir", str(p.data_dir), "--cache-dir", str(p.cache_dir),
                  "--outputs-dir", str(p.outputs_dir), "--confirm", "--max-requests", "5", "--max-usd", "0.01"])


def test_n_per_dataset_selects_staged_subset(ctx, prices_path):
    from ttransfer.pipeline import pilot_questions, staged_questions
    qs = staged_questions(ctx, 3)
    assert len(qs) == 6 and qs == pilot_questions(ctx, 3)
    assert set(q["qid"] for q in pilot_questions(ctx, 2)) <= set(q["qid"] for q in qs)
    assert len(staged_questions(ctx, None)) == 80
    p = ctx.paths
    from ttransfer.cli import build_parser
    args = build_parser().parse_args(["generate", "--n-per-dataset", "3", "--cumulative-budget"])
    assert args.n_per_dataset == 3 and args.cumulative_budget
    assert build_parser().parse_args(["judge"]).n_per_dataset is None
