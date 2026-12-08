import csv
import json

from conftest import FAKE_KEY
from ttransfer import api as api_mod
from ttransfer.audit import WORKSHEET_FIELDS, export_worksheet
from ttransfer.cli import main as cli_main
from ttransfer.nli import StubNLI
from ttransfer.pipeline import analyze, nli_stage
from ttransfer.synthetic import MockTransport


def _all_written_text(*dirs):
    out = []
    for d in dirs:
        for f in d.rglob("*"):
            if f.is_file() and f.suffix in (".jsonl", ".json", ".csv", ".md"):
                out.append((f, f.read_text()))
    return out


def test_no_key_or_auth_header_in_logs_caches_exports(ctx, run_api, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_KEY)
    q = ctx.questions()["nq_open"][0]
    other_key = "sk-proj-ANOTHERFAKEKEY1234567890"
    t = MockTransport(ctx.questions(), fail_statuses=[500],
                      extra_headers={"Authorization": f"Bearer {FAKE_KEY}", "Set-Cookie": "session=abc"},
                      content_overrides={q["question"]: json.dumps({"answer": f"{FAKE_KEY} {other_key}", "confidence": 5})})
    run_api("generate", transport=t)
    run_api("judge", transport=t)
    nli_stage(ctx, StubNLI(), log=lambda *_: None)
    analyze(ctx, StubNLI.backend_id, StubNLI.revision, log=lambda *_: None)
    for ds, qs in ctx.questions().items():
        export_worksheet(ctx.cfg, ctx.prompts, ctx.stores, qs, ctx.paths.outputs_dir / "audit" / f"{ds}.csv")
    files = _all_written_text(ctx.paths.cache_dir, ctx.paths.outputs_dir)
    assert files
    for f, text in files:
        assert FAKE_KEY not in text, f
        assert other_key not in text, f
        assert "authorization" not in text.lower(), f
        assert "bearer" not in text.lower(), f
        assert "session=abc" not in text, f
    assert "[REDACTED]" in (ctx.paths.cache_dir / "generations" / "main_answers.jsonl").read_text()


def test_real_transport_puts_key_only_in_request_header(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_KEY)
    sent = {}

    def fake_urlopen(req, timeout):
        sent["headers"] = dict(req.header_items())
        sent["body"] = req.data.decode()
        raise api_mod.urllib.error.URLError("offline")

    monkeypatch.setattr(api_mod.urllib.request, "urlopen", fake_urlopen)
    resp = api_mod.UrllibTransport("https://example.invalid/v1", 1).post_json("/chat/completions", {"model": "m"})
    assert resp.status is None and FAKE_KEY not in (resp.error or "")
    assert sent["headers"]["Authorization"] == f"Bearer {FAKE_KEY}" and FAKE_KEY not in sent["body"]


def test_judge_request_contains_only_question_answer_references(ctx, run_api):
    _, t = run_api("generate")
    _, tj = run_api("judge")
    judge_posts = [p for p in tj.posts if p["model"] == ctx.cfg["models"]["judge"]]
    assert judge_posts and len(judge_posts) == len(tj.posts)
    forbidden = ["confidence", "entropy", "threshold", "nq_open", "trivia_qa", "trivia", "natural questions", "dataset", "synthetic-"]
    for p in judge_posts:
        assert set(p) == {"model", "messages", "temperature", "max_completion_tokens", "response_format"}
        blob = json.dumps(p).lower()
        for word in forbidden:
            assert word not in blob, word
    # the judge template itself names none of the hidden quantities
    for word in forbidden:
        assert word not in ctx.prompts["judge"].text.lower()


def test_abstentions_and_failures_never_reach_judge(ctx, run_api):
    qs = ctx.questions()["nq_open"][:3]
    t = MockTransport(ctx.questions(), content_overrides={
        qs[0]["question"]: '{"answer": null, "confidence": 40}',
        qs[1]["question"]: '{"answer": "x", "confidence": 40.5}'})
    run_api("generate", transport=t, questions=qs)
    _, tj = run_api("judge", questions=qs)
    judged = " ".join(p["messages"][-1]["content"] for p in tj.posts)
    assert qs[0]["question"] not in judged and qs[1]["question"] not in judged
    assert qs[2]["question"] in judged or len(tj.posts) == 0


def test_audit_worksheet_is_blinded(ctx, run_api):
    run_api("generate")
    run_api("judge")
    qs = ctx.questions()["trivia_qa"]
    path = ctx.paths.outputs_dir / "audit" / "trivia_qa_worksheet.csv"
    n = export_worksheet(ctx.cfg, ctx.prompts, ctx.stores, qs, path)
    assert n == ctx.cfg["audit"]["n_per_dataset"]
    rows = list(csv.DictReader(open(path)))
    assert list(rows[0]) == WORKSHEET_FIELDS
    text = path.read_text().lower()
    for word in ("judge", "correct", "incorrect", "confidence", "entropy"):
        assert word not in text
    assert all(r["human_label"] == "" for r in rows)


def test_nli_stage_runs_without_api_key_or_client(ctx, run_api, monkeypatch):
    run_api("generate")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    def boom(*a, **k):
        raise AssertionError("API client must not be constructed in the NLI stage")

    monkeypatch.setattr(api_mod.ApiClient, "__init__", boom)
    monkeypatch.setattr(api_mod.UrllibTransport, "__init__", boom)
    p = ctx.paths
    rc = cli_main(["nli", "--profile", "synthetic", "--data-dir", str(p.data_dir), "--cache-dir", str(p.cache_dir),
                   "--outputs-dir", str(p.outputs_dir), "--nli-backend", "stub"])
    assert rc == 0
    from ttransfer.store import JsonlStore, CLUSTERS
    assert len(JsonlStore(p.cache_dir, CLUSTERS).records()) == 80
