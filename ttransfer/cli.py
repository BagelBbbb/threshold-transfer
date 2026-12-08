"""Command-line entry point: ``python -m ttransfer <command>`` (run from threshold_transfer/)."""

import argparse
import json
import os
import sys

from .config import DATASET_NAMES, apply_profile, load_config, resolve_paths


def _common(p):
    p.add_argument("--config", default=None)
    p.add_argument("--profile", default="real", help="real | synthetic | budget200 | budget100 | local200 (see config profiles)")
    p.add_argument("--data-dir")
    p.add_argument("--cache-dir")
    p.add_argument("--outputs-dir")


def _ctx(args):
    from .pipeline import Context
    cfg = apply_profile(load_config(args.config), args.profile)
    return Context.create(cfg, resolve_paths(cfg, args.profile, args.data_dir, args.cache_dir, args.outputs_dir))


def _api_args(p):
    p.add_argument("--confirm", action="store_true", help="actually send requests (default: dry run)")
    p.add_argument("--max-requests", type=int, help="cap on HTTP attempts, retries included")
    p.add_argument("--max-usd", type=float, help="cap on spend (measured or conservative upper estimate)")
    p.add_argument("--prices", default=None, help="price config (default config/prices.json)")
    p.add_argument("--cumulative-budget", action="store_true",
                   help="caps include every completion attempt already logged (resumes, other stages)")


def _nli_args(p):
    p.add_argument("--nli-backend", choices=["deberta", "stub"], default="deberta")
    p.add_argument("--nli-revision", default=None, help="pinned checkpoint revision (overrides config)")


def _nli_identity(cfg, args):
    if args.nli_backend == "stub":
        from .nli import StubNLI
        return StubNLI.backend_id, StubNLI.revision
    return cfg["nli"]["model"], args.nli_revision or cfg["nli"]["revision"]


def build_parser():
    ap = argparse.ArgumentParser(prog="ttransfer")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("download-data", help="REAL: download NQ-Open/TriviaQA, sample, write primary split (network)")
    _common(p)
    p.add_argument("--nq-revision", default=None)
    p.add_argument("--trivia-revision", default=None)

    p = sub.add_parser("prompts", help="list prompt templates and SHA-256 hashes")

    for name, help_ in (("pilot", "API pilot on a few questions (dry run unless --confirm)"),
                        ("generate", "full run: main answers + entropy samples (dry run unless --confirm)"),
                        ("judge", "full run: judge main answers (dry run unless --confirm)")):
        p = sub.add_parser(name, help=help_)
        _common(p)
        _api_args(p)
        p.add_argument("--n-per-dataset", type=int, default=5 if name == "pilot" else None,
                       help="questions per dataset in fixed pilot order" + ("" if name == "pilot" else " (default: all)"))

    p = sub.add_parser("local", help="local open-weight inference for generation or judging (GPU; no API)")
    _common(p)
    p.add_argument("--stage", choices=["generate", "judge"], required=True)
    p.add_argument("--n-per-dataset", type=int, default=None, help="questions per dataset in fixed pilot order (default: all)")
    p.add_argument("--device", default=None)
    p.add_argument("--batch-size", type=int, default=None)

    p = sub.add_parser("download-models", help="REAL: download the profile's pinned local checkpoints into HF_HOME (network)")
    _common(p)

    p = sub.add_parser("nli", help="NLI + semantic entropy from cached generations (no API; DeltaAI job)")
    _common(p)
    _nli_args(p)
    p.add_argument("--device", default=None)
    p.add_argument("--batch-size", type=int, default=None)

    p = sub.add_parser("analyze", help="threshold transfer statistics from caches (CPU, no API)")
    _common(p)
    _nli_args(p)
    p.add_argument("--allow-incomplete", action="store_true")
    p.add_argument("--labels-dir", default=None, help="dir with <dataset>_human_labels.csv")

    p = sub.add_parser("audit-export", help="write blinded human-audit worksheets")
    _common(p)

    p = sub.add_parser("estimate-cost", help="project full-run cost from pilot token usage (ESTIMATE)")
    _common(p)
    p.add_argument("--prices", default=None)

    p = sub.add_parser("derive-sample", help="offline: smaller same-seed sample from another profile's data (before paid calls)")
    _common(p)
    p.add_argument("--from-profile", required=True)

    p = sub.add_parser("plan-cost", help="offline: upper-bound USD for the profile's questions from the actual prompts")
    _common(p)
    p.add_argument("--prices", default=None)

    p = sub.add_parser("synthetic-demo", help="end-to-end SYNTHETIC run with mock API and stub NLI (offline)")
    p.add_argument("--config", default=None)
    p.add_argument("--n-per-dataset", type=int, default=None)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.cmd == "prompts":
        from .prompts import list_templates
        for t in list_templates():
            print(f"{t.name}.txt  sha256={t.sha256}")
        return 0
    if args.cmd == "synthetic-demo":
        from .demo import run_synthetic_demo
        cfg = load_config(args.config)
        run_synthetic_demo(cfg, resolve_paths(cfg, "synthetic"), n_per_dataset=args.n_per_dataset)
        return 0
    if args.cmd == "derive-sample":
        from .data import derive_subset
        from .pipeline import paid_call_count
        from .store import Stores
        base = load_config(args.config)
        src_cfg, dst_cfg = apply_profile(base, args.from_profile), apply_profile(base, args.profile)
        src_paths = resolve_paths(src_cfg, args.from_profile)
        dst_paths = resolve_paths(dst_cfg, args.profile, args.data_dir, args.cache_dir, args.outputs_dir)
        if paid_call_count(Stores(src_paths.cache_dir)):
            raise SystemExit(f"refusing: paid calls already started for profile {args.from_profile}; keep its question IDs")
        manifests = derive_subset(src_cfg, src_paths.data_dir, dst_cfg, dst_paths.data_dir)
        print(json.dumps(manifests, indent=2))
        return 0
    if args.cmd == "download-data":
        from .data import download_dataset, write_primary_split
        cfg = apply_profile(load_config(args.config), args.profile)
        paths = resolve_paths(cfg, args.profile, args.data_dir, args.cache_dir, args.outputs_dir)
        for ds, rev in (("nq_open", args.nq_revision), ("trivia_qa", args.trivia_revision)):
            _, manifest = download_dataset(cfg, ds, paths.data_dir, rev)
            print(json.dumps(manifest, indent=2))
        write_primary_split(cfg, paths.data_dir)
        return 0

    ctx = _ctx(args)
    if args.cmd in ("pilot", "generate", "judge"):
        from .pipeline import api_stage, staged_questions
        ctx.is_synthetic()
        qs = staged_questions(ctx, args.n_per_dataset)
        res = api_stage(ctx, args.cmd, qs, confirm=args.confirm, max_requests=args.max_requests,
                        max_usd=args.max_usd, prices_path=args.prices, cumulative_budget=args.cumulative_budget)
        print(json.dumps(res, indent=2))
    elif args.cmd == "local":
        from .local import TransformersChatEngine, run_local_stage
        from .pipeline import staged_questions
        ctx.is_synthetic()
        loc = ctx.cfg["local"]
        device = args.device or loc["device"]
        res = run_local_stage(ctx, args.stage, staged_questions(ctx, args.n_per_dataset),
                              lambda model, rev, dtype: TransformersChatEngine(model, rev, dtype, device),
                              batch_size=args.batch_size or loc["batch_size"])
        print(json.dumps(res, indent=2))
    elif args.cmd == "download-models":
        from huggingface_hub import snapshot_download
        from .local import check_pinned, local_models
        check_pinned(ctx.cfg)
        for model, rev in local_models(ctx.cfg).items():
            path = snapshot_download(model, revision=rev)
            ctx.stores.local_runs.append({"key": f"download:{model}@{rev}", "event": "download", "model": model,
                                          "revision": rev, "snapshot_dir_name": os.path.basename(path)})
            print(f"{model}@{rev} -> {path}")
    elif args.cmd == "nli":
        from .nli import DebertaNLI, StubNLI
        from .pipeline import nli_stage
        if args.nli_backend == "stub":
            backend = StubNLI()
        else:
            c = ctx.cfg["nli"]
            backend = DebertaNLI(c["model"], args.nli_revision or c["revision"], args.device or c["device"], args.batch_size or c["batch_size"])
        print(json.dumps(nli_stage(ctx, backend), indent=2))
    elif args.cmd == "analyze":
        from .pipeline import analyze
        backend_id, rev = _nli_identity(ctx.cfg, args)
        res = analyze(ctx, backend_id, rev, args.allow_incomplete, args.labels_dir)
        print(f"data source: {res['data_source']}")
    elif args.cmd == "audit-export":
        from .audit import export_worksheet
        qs = ctx.questions()
        for ds in DATASET_NAMES:
            path = ctx.paths.outputs_dir / "audit" / f"{ds}_worksheet.csv"
            n = export_worksheet(ctx.cfg, ctx.prompts, ctx.stores, qs[ds], path)
            print(f"{ds}: {n} items -> {path}")
    elif args.cmd == "plan-cost":
        from .budget import load_prices
        from .costs import upper_cost_plan
        from .pipeline import all_questions
        prices = load_prices([ctx.cfg["models"]["answer"], ctx.cfg["models"]["judge"]], args.prices)
        print(json.dumps(upper_cost_plan(ctx.cfg, ctx.prompts, all_questions(ctx), prices), indent=2))
    elif args.cmd == "estimate-cost":
        from .budget import load_prices
        from .costs import estimate_full_run
        prices = load_prices([ctx.cfg["models"]["answer"], ctx.cfg["models"]["judge"]], args.prices)
        print(json.dumps(estimate_full_run(ctx.stores.attempts.records(), ctx.cfg, prices), indent=2))
    return 0
