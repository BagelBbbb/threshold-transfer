"""Stage orchestration shared by the CLI and the tests."""

import json
from dataclasses import dataclass
from pathlib import Path

from . import analysis, audit, records as records_mod
from .api import ApiClient, UrllibTransport
from .budget import Budget, PricesMissing, load_prices, prior_usage, request_cost_upper
from .config import DATASET_NAMES
from .data import load_primary_split, load_questions, split_for_seed
from .entropy import run_semantic_entropy
from .generation import plan_generation, plan_judging, run_jobs
from .hashing import hash_rank
from .nli import CachedNLI
from .plotting import plot_risk_diffs
from .prompts import load_prompts
from .store import Stores, write_json, write_text
from .synthetic import SYNTHETIC_BANNER


class IncompleteRecords(RuntimeError):
    pass


@dataclass
class Context:
    cfg: dict
    paths: object
    prompts: dict
    stores: Stores

    @classmethod
    def create(cls, cfg, paths, fsync=True, prompt_dir=None):
        return cls(cfg, paths, load_prompts(cfg, prompt_dir), Stores(paths.cache_dir, fsync))

    def questions(self):
        return load_questions(self.cfg, self.paths.data_dir)

    def manifests(self):
        return {ds: json.loads((Path(self.paths.data_dir) / ds / "manifest.json").read_text()) for ds in DATASET_NAMES}

    def is_synthetic(self) -> bool:
        flags = {m.get("synthetic") for m in self.manifests().values()}
        if flags != {True} and flags != {False}:
            raise RuntimeError("mixed synthetic/real data manifests")
        synthetic = flags == {True}
        if synthetic != (self.paths.profile == "synthetic"):
            raise RuntimeError(f"profile '{self.paths.profile}' does not match data (synthetic={synthetic}); keep them separate")
        return synthetic


def staged_questions(ctx, n_per_dataset=None):
    """All questions, or the first n per dataset in the fixed pilot order (pilot questions come first)."""
    return all_questions(ctx) if n_per_dataset is None else pilot_questions(ctx, n_per_dataset)


def paid_call_count(stores) -> int:
    """Completion attempts and generation records in a cache: nonzero means paid calls have started."""
    from .budget import COMPLETION_STAGES
    attempts = sum(r.get("stage") in COMPLETION_STAGES for r in stores.attempts.records())
    return attempts + len(stores.main.records()) + len(stores.samples.records()) + len(stores.judge.records())


def pilot_questions(ctx, n_per_dataset):
    qs = ctx.questions()
    seed = ctx.cfg["sampling"]["seed"]
    return [q for ds in DATASET_NAMES for q in sorted(qs[ds], key=lambda q: hash_rank(f"pilot:{seed}", q["qid"]))[:n_per_dataset]]


def all_questions(ctx):
    qs = ctx.questions()
    return [q for ds in DATASET_NAMES for q in qs[ds]]


def describe_plan(jobs, prices=None) -> dict:
    by_stage = {}
    for j in jobs:
        by_stage[j.stage] = by_stage.get(j.stage, 0) + 1
    out = {"pending_requests_by_stage": by_stage, "pending_requests": len(jobs)}
    if prices:
        out["upper_bound_usd_without_retries"] = round(sum(request_cost_upper(j.payload, prices) for j in jobs), 6)
    if jobs:
        out["example_request"] = jobs[0].payload
    return out


def api_stage(ctx, stage, questions, transport=None, confirm=False, max_requests=None, max_usd=None,
              prices_path=None, sleep=None, log=print, cumulative_budget=False) -> dict:
    """stage: 'generate' | 'judge' | 'pilot'. Without confirm this is a dry run that sends nothing.

    With ``cumulative_budget`` the caps cover every completion attempt already in the attempt log
    (earlier invocations, resumed runs, and other stages), not just this invocation.
    """
    from .generation import is_local
    if is_local(ctx.cfg):
        raise RuntimeError(f"profile '{ctx.paths.profile}' uses the local backend; run `python -m ttransfer local` instead")
    models = [ctx.cfg["models"]["answer"], ctx.cfg["models"]["judge"]]
    try:
        prices = load_prices(models, prices_path)
    except PricesMissing as e:
        if confirm:
            raise
        prices, log_msg = None, f"NOTE: {e} (real runs will refuse)"
        log(log_msg)
    planned = plan_judging(ctx.cfg, ctx.prompts, ctx.stores, questions) if stage == "judge" else \
        plan_generation(ctx.cfg, ctx.prompts, ctx.stores, questions)
    if not confirm:
        plan = describe_plan(planned, prices)
        plan["dry_run"] = True
        if stage == "pilot":
            plan["note"] = "judge requests are planned after generation and are not included above"
        return plan
    if max_requests is None or max_usd is None:
        raise ValueError("--confirm requires --max-requests and --max-usd")
    if transport is None:
        transport = UrllibTransport(ctx.cfg["api"]["base_url"], ctx.cfg["api"]["timeout_s"])
    prior = prior_usage(ctx.stores.attempts.records(), prices) if cumulative_budget else {"requests": 0, "usd": 0.0}
    budget = Budget(max_requests, max_usd, prices, prior["requests"], prior["usd"])
    log(f"budget: {prior['requests']} prior attempts, {prior['usd']:.4f} USD prior spend counted"
        if cumulative_budget else "budget: caps apply to this invocation only")
    kw = {"sleep": sleep} if sleep else {}
    client = ApiClient(transport, ctx.stores.attempts, budget, ctx.cfg["api"]["max_attempts"], ctx.cfg["api"]["backoff_base_s"], **kw)
    client.check_models(models)
    done = run_jobs(planned, client, ctx.stores, _progress(log))
    if stage == "pilot":
        done += run_jobs(plan_judging(ctx.cfg, ctx.prompts, ctx.stores, questions), client, ctx.stores, _progress(log))
    return {"dry_run": False, "completed": len(done), "budget": budget.summary()}


def _progress(log):
    def f(i, n, job):
        if i == n or i % 50 == 0:
            log(f"  {i}/{n} requests processed (last: {job.stage} {job.question['qid']})")
    return f


def nli_stage(ctx, backend, questions=None, log=print):
    cached = CachedNLI(backend, ctx.stores.nli, ctx.prompts["nli"])
    qs = questions if questions is not None else all_questions(ctx)
    recs = run_semantic_entropy(ctx.cfg, ctx.prompts, ctx.stores, cached, qs,
                                lambda i, n: log(f"  {i}/{n} questions") if i % 100 == 0 or i == n else None)
    counts = {}
    for r in recs:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    return counts


def build_all_records(ctx, nli_backend_id, nli_revision):
    qs = ctx.questions()
    return {ds: records_mod.build_records(ctx.cfg, ctx.prompts, ctx.stores, qs[ds], nli_backend_id, nli_revision) for ds in DATASET_NAMES}


def compute_analysis(ctx, nli_backend_id, nli_revision, allow_incomplete=False, labels_dir=None) -> dict:
    """Full analysis in memory; writes nothing."""
    synthetic = ctx.is_synthetic()
    recs = build_all_records(ctx, nli_backend_id, nli_revision)
    counts = {ds: records_mod.status_counts(r) for ds, r in recs.items()}
    incomplete = {ds: c["n"] - c["complete"] for ds, c in counts.items()}
    if any(incomplete.values()) and not allow_incomplete:
        raise IncompleteRecords(f"incomplete records {incomplete}; formal analysis needs complete records "
                                f"(use --allow-incomplete for a labeled exploratory run). Counts: {json.dumps(counts)}")
    cfg = ctx.cfg
    primary_split = load_primary_split(cfg, ctx.paths.data_dir)
    primary = analysis.analyze_split(recs, primary_split, cfg, with_bootstrap=True)
    qs = ctx.questions()
    repeats = []
    for i in range(1, cfg["splits"]["n_repeats"] + 1):
        seed = cfg["splits"]["repeat_seed_base"] + i
        split = split_for_seed(cfg, qs, seed)
        repeats.append({"repetition": i, "seed": seed, "result": analysis.analyze_split(recs, split, cfg, with_bootstrap=False)})
    label = "SYNTHETIC" if synthetic else ("REAL (EXPLORATORY: incomplete records)" if any(incomplete.values()) else "REAL")
    audit_status = {}
    for ds in DATASET_NAMES:
        lp = Path(labels_dir) / f"{ds}_human_labels.csv" if labels_dir else None
        audit_status[ds] = audit.agreement(cfg, ctx.prompts, ctx.stores, qs[ds], lp)
    result = {"data_source": label, "banner": SYNTHETIC_BANNER if synthetic else None,
              "nli": {"backend": nli_backend_id, "revision": nli_revision}, "status_counts": counts,
              "primary": {"split_seed": primary_split[DATASET_NAMES[0]]["seed"], "result": primary},
              "repeated_splits": {"description": "sensitivity analysis; repetitions share questions and are not independent",
                                  "summary": analysis.summarize_repeats(repeats), "repetitions": repeats},
              "human_audit": audit_status}
    return result


def analyze(ctx, nli_backend_id, nli_revision, allow_incomplete=False, labels_dir=None, log=print) -> dict:
    """compute_analysis plus results.json, report.md, and the plot under outputs/<profile>/analysis/."""
    result = compute_analysis(ctx, nli_backend_id, nli_revision, allow_incomplete, labels_dir)
    out = Path(ctx.paths.outputs_dir) / "analysis"
    write_json(out / "results.json", result)
    plot_risk_diffs(result["repeated_splits"]["repetitions"], result["primary"]["result"],
                    out / "risk_diff_repeated_splits.png", "[SYNTHETIC] " if result["banner"] else "")
    write_text(out / "report.md", render_report(result))
    log(f"wrote {out}")
    return result


def _f(x, pct=False, nd=3):
    if x is None:
        return "n/a"
    return f"{x * 100:.1f}%" if pct else f"{x:.{nd}f}"


def _ci(ci, pp=False):
    if not ci or ci[0] is None:
        return "n/a"
    return f"[{ci[0]:+.1f}, {ci[1]:+.1f}]" if pp else f"[{ci[0] * 100:.1f}%, {ci[1] * 100:.1f}%]"


def _pp(x):
    return "n/a" if x is None else f"{x:+.2f}"


def render_report(res, plot_link=True) -> str:
    L = [f"# Threshold transfer analysis — {res['data_source']}", ""]
    if res["banner"]:
        L += [f"> **{res['banner']}**", ""]
    L += [f"NLI backend: `{res['nli']['backend']}` @ `{res['nli']['revision']}`", "", "## Record status", "", "```",
          json.dumps(res["status_counts"], indent=2), "```", ""]
    prim = res["primary"]["result"]
    for sig, block in prim.items():
        L += [f"## {sig} (primary split seed {res['primary']['split_seed']})", "",
              "| calibration dataset | threshold | distinct candidates | accepted | errors | risk | coverage |",
              "|---|---|---|---|---|---|---|"]
        for ds, s in block["calibration_selection"].items():
            thr = "none qualifies" if not s["available"] else _f(s["threshold"], nd=4)
            L.append(f"| {ds} | {thr} | {s['n_candidates']} | {s['accepted']} | {s['errors']} | {_f(s['risk'], True)} | {_f(s['coverage'], True)} |")
        L += ["", "| direction | policy | threshold | accepted | errors | risk | 95% CP | above 10%? | coverage |", "|---|---|---|---|---|---|---|---|---|"]
        for d, c in block["transfer"].items():
            if not c["available"]:
                L.append(f"| {d} | — | — | — | — | — | — | — | {c['reason']} |")
                continue
            for pol in ("transferred", "local"):
                p = c[pol]
                L.append(f"| {d} | {pol} | {_f(c[pol + '_threshold'], nd=4)} | {p['accepted']} | {p['errors']} | {_f(p['risk'], True)} | "
                         f"{_ci(p['risk_ci95_clopper_pearson'])} | {'yes' if p['above_target'] else 'no'} | {_f(p['coverage'], True)} |")
        L += ["", "| direction | risk diff (pp) | 95% bootstrap CI | fraction defined | coverage diff (pp) | 95% bootstrap CI |", "|---|---|---|---|---|---|"]
        for d, c in block["transfer"].items():
            if c["available"]:
                b = c["bootstrap"]
                rd = "n/a" if c["risk_diff_pp"] is None else f"{c['risk_diff_pp']:+.2f}"
                L.append(f"| {d} | {rd} | {_ci(b['risk_diff_pp_ci95_percentile'], True)} | {b['fraction_risk_diff_defined']:.3f} | "
                         f"{c['coverage_diff_pp']:+.2f} | {_ci(b['coverage_diff_pp_ci95_percentile'], True)} |")
        L.append("")
    L += ["## Repeated splits (sensitivity analysis; splits share questions)", "",
          "| signal:direction | available | risk diff defined | median risk diff (pp) | range | median coverage diff (pp) |", "|---|---|---|---|---|---|"]
    for k, s in res["repeated_splits"]["summary"].items():
        rd, cd = s["risk_diff_pp"] or {}, s["coverage_diff_pp"] or {}
        rng = f"[{rd['min']:+.2f}, {rd['max']:+.2f}]" if rd else "n/a"
        L.append(f"| {k} | {s['n_available']}/{s['n_repeats']} | {s['n_risk_diff_defined']} | "
                 f"{_pp(rd.get('median'))} | {rng} | {_pp(cd.get('median'))} |")
    if plot_link:
        L += ["", "![risk differences](risk_diff_repeated_splits.png)"]
    L += ["", "## Human audit of judge labels", ""]
    for ds, a in res["human_audit"].items():
        L.append(f"- {ds}: " + (f"{a['agreement_count']}/{a['n_items']} agree ({a['agreement_rate']:.1%})" if a["status"] == "complete" else f"pending ({a['n_items']} items selected)"))
    return "\n".join(L) + "\n"
