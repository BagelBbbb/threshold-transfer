"""Local (open-weight) inference backend for answers, entropy samples, and judging. No API access.

Requests use the same prompt templates, cache keys, record schema, and strict parsers as the OpenAI
path. Only the payload differs: it names the Hugging Face model, its pinned commit, the dtype, and the
decoding rule, so local records never share cache keys with API records.

Decoding (``LOCAL_DECODING``):
* The chat template is applied with the generation prompt, then the assistant turn is prefilled with
  the opening of the required JSON object up to its first key (``assistant_prefill`` per role:
  ``{"answer":`` for answers and samples, ``{"correct":`` for the judge). This is the local stand-in
  for the API's JSON-object mode. The stored content is the prefill plus the generated text; it is
  parsed strictly and never repaired.
* Temperature 0 takes the argmax token. Temperature T > 0 samples from softmax(logits / T) over the
  full vocabulary (no top-k, top-p, or repetition penalty) with a per-request ``torch.Generator``
  seeded from the request's cache key, so a sample does not depend on which other requests share
  its batch (up to floating-point differences from padding).
* Generation stops at the model's end-of-turn tokens or at ``max_new_tokens`` (finish_reason
  ``stop`` or ``length``).

The torch/transformers engine is imported lazily; tests use a fake engine.
"""

import copy
import os
import platform
import socket
from pathlib import Path
from datetime import datetime, timezone

from .api import CallResult
from .generation import plan_generation, plan_judging, store_result
from .hashing import stable_hash

LOCAL_DECODING = "firstkey-prefill_argmax-or-fullvocab-multinomial_per-request-seed_v2"


class LocalConfigError(RuntimeError):
    pass


def local_payload(cfg, role, model, messages, params) -> dict:
    loc = cfg["local"]
    return {"backend": "local", "engine": "transformers", "model": model, "revision": loc["revisions"].get(model),
            "dtype": loc["dtype"], "messages": messages, "assistant_prefill": loc["assistant_prefill"][role],
            "temperature": params["temperature"], "max_new_tokens": params["max_completion_tokens"],
            "decoding": LOCAL_DECODING}


def request_seed(cache_key: str) -> int:
    """Deterministic 60-bit seed per request (and per sample index, which is part of the key)."""
    return int(cache_key[:15], 16)


def local_models(cfg) -> dict:
    """Every Hugging Face checkpoint the local run uses, with its pinned revision."""
    models = {cfg["models"]["answer"], cfg["models"]["judge"]}
    out = {m: cfg["local"]["revisions"].get(m) for m in sorted(models)}
    out[cfg["nli"]["model"]] = cfg["nli"]["revision"]
    return out


def check_pinned(cfg):
    missing = [m for m, rev in local_models(cfg).items() if not rev]
    if missing:
        raise LocalConfigError(f"unpinned checkpoints {missing}; set local.revisions / nli.revision to commit SHAs")


def _now():
    return datetime.now(timezone.utc).isoformat()


def draw_seed(cache_key: str, draw: int) -> int:
    """Draw 1 uses the request seed; later draws (redraws of malformed samples) get their own seeds."""
    return request_seed(cache_key if draw == 1 else stable_hash([cache_key, "draw", draw]))


def _batches(work, batch_size):
    """Group (job, draw) pairs by output limit, order by prompt length to limit padding, then cut into batches."""
    groups = {}
    for j, draw in work:
        groups.setdefault(j.payload["max_new_tokens"], []).append((j, draw))
    for _, group in sorted(groups.items()):
        group.sort(key=lambda w: sum(len(m["content"]) for m in w[0].payload["messages"]))
        for start in range(0, len(group), batch_size):
            yield group[start:start + batch_size]


def pending_redraws(cfg, prompts, stores, questions, max_draws):
    """Entropy samples whose latest draw failed parsing and that have draws left.

    Samples use temperature > 0, so a malformed draw is redrawn with a new seed: the sample then
    comes from the model's distribution conditioned on a well-formed answer (rejection sampling), the
    local counterpart of the API's JSON mode. Greedy main answers and judge calls are never redrawn,
    since a redraw would reproduce the same output. Every draw stays in the append-only cache.
    """
    from .generation import sample_jobs
    from .parsing import PARSE_FAILURE
    out = []
    for q in questions:
        for j in sample_jobs(cfg, prompts, q):
            rec = stores.samples.get(j.key)
            draw = (rec or {}).get("draw", 1)
            if rec and rec["status"] == PARSE_FAILURE and j.payload["temperature"] > 0 and draw < max_draws:
                out.append((j, draw + 1))
    return out


def run_local_stage(ctx, stage, questions, engine_factory, batch_size=32, log=print) -> dict:
    """stage: 'generate' (main answers + samples) or 'judge'. Resumes from the cache like the API path.

    ``engine_factory(model, revision, dtype)`` returns an object with ``generate(rows)``, ``info()``,
    and ``close()``. One engine is loaded per model and closed before the next one is loaded. In the
    generate stage, malformed samples are redrawn up to ``local.max_sample_draws`` draws in total.
    """
    cfg = ctx.cfg
    check_pinned(cfg)
    max_draws = cfg["local"].get("max_sample_draws", 1)
    planned = plan_judging(cfg, ctx.prompts, ctx.stores, questions) if stage == "judge" else \
        plan_generation(cfg, ctx.prompts, ctx.stores, questions)
    work = [(j, 1) for j in planned]
    if stage == "generate":
        work += pending_redraws(cfg, ctx.prompts, ctx.stores, questions, max_draws)
    by_model = {}
    for j, draw in work:
        if j.payload.get("backend") != "local":
            raise LocalConfigError("profile is not configured for the local backend")
        by_model.setdefault((j.payload["model"], j.payload["revision"], j.payload["dtype"]), []).append((j, draw))
    summary = {"stage": stage, "pending_requests": len(work), "models": {}}
    for (model, revision, dtype), model_work in by_model.items():
        run_id = stable_hash({"stage": stage, "model": model, "revision": revision, "started": _now()})
        engine = engine_factory(model, revision, dtype)
        info = engine.info()
        ctx.stores.local_runs.append({"key": run_id, "event": "start", "stage": stage, "model": model,
                                      "requested_revision": revision, "pending": len(model_work), "batch_size": batch_size,
                                      "max_sample_draws": max_draws, "decoding": LOCAL_DECODING, "engine": info,
                                      "host": socket.gethostname(), "platform": platform.platform(),
                                      "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "started_at": _now()})
        if info.get("resolved_revision") != revision:
            raise LocalConfigError(f"{model}: loaded revision {info.get('resolved_revision')} != pinned {revision}")
        statuses, done, redraws = {}, 0, 0
        try:
            while model_work:
                for batch in _batches(model_work, batch_size):
                    rows = [{"messages": j.payload["messages"], "prefill": j.payload["assistant_prefill"],
                             "temperature": j.payload["temperature"], "max_new_tokens": j.payload["max_new_tokens"],
                             "seed": draw_seed(j.key, draw)} for j, draw in batch]
                    for (j, draw), row, out in zip(batch, rows, engine.generate(rows)):
                        result = CallResult(ok=True, content=out["content"], finish_reason=out["finish_reason"], attempts=draw,
                                            usage={"prompt_tokens": out["prompt_tokens"], "completion_tokens": out["completion_tokens"]})
                        rec = store_result(j, result, ctx.stores, extra={"backend": "local", "seed": row["seed"],
                                                                         "draw": draw, "local_run": run_id})
                        statuses[rec["status"]] = statuses.get(rec["status"], 0) + 1
                        redraws += draw > 1
                    done += len(batch)
                    log(f"  {model}: {done} requests processed")
                model_work = pending_redraws(cfg, ctx.prompts, ctx.stores, questions, max_draws) if stage == "generate" else []
        finally:
            engine.close()
        ctx.stores.local_runs.append({"key": run_id + ":end", "event": "end", "run": run_id, "stage": stage,
                                      "model": model, "completed": done, "redraws": redraws, "statuses": statuses,
                                      "finished_at": _now()})
        summary["models"][model] = {"revision": revision, "completed": done, "redraws": redraws, "statuses": statuses}
    return summary


class TransformersChatEngine:
    """Batched chat generation with Hugging Face transformers on one device (see module docstring)."""

    def __init__(self, model, revision, dtype="bfloat16", device="cuda"):
        import torch  # lazy: heavy, only on the GPU node
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

        self.torch, self.model_id, self.revision, self.device = torch, model, revision, device
        self.tok = AutoTokenizer.from_pretrained(model, revision=revision)
        self.tok.padding_side = "left"
        # use_kernels=False: plain PyTorch modules only, no kernels fetched from the Hub at load time.
        self.model = AutoModelForCausalLM.from_pretrained(model, revision=revision, dtype=getattr(torch, dtype),
                                                          device_map=device, use_kernels=False).eval()
        stop = self.model.generation_config.eos_token_id
        stop = set(stop if isinstance(stop, list) else [stop]) | {self.tok.eos_token_id}
        self.stop_ids = sorted(i for i in stop if i is not None)
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.stop_ids[0]
        # A clean generation config: the checkpoint's sampling defaults (top-k, top-p, repetition
        # penalty) must not apply. All token choices happen in _RowSampler.
        self.gen_config = GenerationConfig(do_sample=False, num_beams=1, eos_token_id=self.stop_ids,
                                           pad_token_id=self.pad_id, repetition_penalty=1.0)
        self.model.generation_config = self.gen_config
        self.dtype = dtype

    def info(self) -> dict:
        import transformers
        from huggingface_hub import try_to_load_from_cache
        t = self.torch
        # The commit whose snapshot the weights were read from (transformers 5 leaves config._commit_hash unset).
        config_path = try_to_load_from_cache(self.model_id, "config.json", revision=self.revision)
        return {"model": self.model_id, "requested_revision": self.revision,
                "resolved_revision": Path(config_path).parent.name if isinstance(config_path, str) else None,
                "dtype": self.dtype, "device": self.device,
                "device_name": t.cuda.get_device_name(0) if t.cuda.is_available() else None,
                "torch": t.__version__, "cuda": t.version.cuda, "transformers": transformers.__version__,
                "use_kernels": self.model.use_kernels, "stop_token_ids": self.stop_ids, "pad_token_id": self.pad_id,
                "generation_config": self.gen_config.to_dict()}

    def generate(self, rows):
        t = self.torch
        from transformers import LogitsProcessorList

        prompts = [self.tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True) + r["prefill"]
                   for r in rows]
        enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
        sampler = _RowSampler(t, [r["temperature"] for r in rows], [r["seed"] for r in rows], self.model.device)
        gen_config = copy.deepcopy(self.gen_config)
        gen_config.max_new_tokens = max(r["max_new_tokens"] for r in rows)
        with t.no_grad():
            out = self.model.generate(**enc, generation_config=gen_config, logits_processor=LogitsProcessorList([sampler]))
        new = out[:, enc["input_ids"].shape[1]:].tolist()
        results = []
        for r, row_ids, n_prompt in zip(rows, new, enc["attention_mask"].sum(dim=1).tolist()):
            row_ids = row_ids[:r["max_new_tokens"]]
            end = next((i for i, tok in enumerate(row_ids) if tok in self.stop_ids), None)
            gen = row_ids if end is None else row_ids[:end]
            results.append({"content": r["prefill"] + self.tok.decode(gen, skip_special_tokens=True),
                            "finish_reason": "length" if end is None else "stop",
                            "prompt_tokens": int(n_prompt), "completion_tokens": len(gen) + (end is not None)})
        return results

    def close(self):
        del self.model
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()


class _RowSampler:
    """Logits processor that picks each row's next token itself and returns a one-hot mask.

    Rows with temperature 0 take the argmax; other rows sample from the full softmax at their
    temperature using their own seeded generator. Greedy decoding then follows the chosen token.
    """

    def __init__(self, torch, temperatures, seeds, device):
        self.torch, self.temps = torch, temperatures
        self.gens = [torch.Generator(device=device).manual_seed(s) for s in seeds]

    def __call__(self, input_ids, scores):
        t = self.torch
        choice = []
        for i, temp in enumerate(self.temps):
            if temp == 0:
                choice.append(int(scores[i].argmax()))
            else:
                probs = t.softmax(scores[i].float() / temp, dim=-1)
                choice.append(int(t.multinomial(probs, 1, generator=self.gens[i])))
        out = t.full_like(scores, float("-inf"))
        out[t.arange(len(choice), device=scores.device), t.tensor(choice, device=scores.device)] = 0.0
        return out
