# Abstention threshold transfer in black-box LLM uncertainty quantification (Week 14)

**Research question.** Suppose an abstention threshold is selected on Natural Questions (NQ-Open) or TriviaQA and then applied to the other dataset. Compared with a threshold selected locally on the target dataset, how do the error rate among accepted answers (risk) and the coverage change?

This project is a black-box extension of the threshold-transfer experiment in Bakman et al. (ACL 2025).

- **Primary outcome:** the paired risk difference, transferred minus local, in percentage points, on the same target test set.
- **Secondary outcome:** whether risk exceeds 10%.

> **Status (2026-12-08): one real run, local open-weight models, no API.** Profile `local200`: 200 questions per dataset, 60 / 140 split, on DeltaAI (Slurm jobs 3748235 and 3748250; see §8.8). The answer model is `Qwen/Qwen2.5-7B-Instruct`, the judge is `Qwen/Qwen2.5-32B-Instruct`, and NLI uses `microsoft/deberta-large-mnli`, each at a pinned commit. With the pre-specified 10% risk target, no calibration set has a qualifying threshold for either signal, so the transfer comparison is undefined. The tables and plots are in Week 14 of `Leo Li.ipynb`. No OpenAI API request has been made. The GPT-4o-mini / GPT-4.1-mini design below is still unrun. Synthetic outputs are labeled `SYNTHETIC` and go only to `*/synthetic`.

> **Deadline risk.** The OpenAI deprecations page lists **both** model snapshots used here for shutdown on **Jan 14, 2027** (see Reference verification below). The full run must finish before then. Otherwise the snapshots, and with them reproducibility, become unavailable.

---

## 1. Reference verification

Checked on 2026-12-07. The paper PDF was downloaded from the ACL Anthology (26 PDF pages, proceedings pages 29531–29556).

Printed page numbers were read from the page-number footer of each PDF page. For example, the footer "29533" ends PDF page 3.

| Item | Result | Where |
|---|---|---|
| Correctness judge in the paper | **Verified**: GPT-4o-mini is used as the "correctness evaluator", given the query, the generated response, and the ground truth(s) | §2.2 footnote, p. 29533 |
| Judge details | **Verified**: the judge is GPT-4o-mini, using "the same prompt as in" Wei et al. (2024a). Question–generation pairs where the LLM refuses to answer are excluded. | Appendix E.2, pp. 29548–29549 |
| Number of UE methods | **Verified**: "19 UE methods" | §2.3, p. 29533 (also the abstract, p. 29531) |
| Answer-generation models | **Verified**: Llama-3-8B and GPT-4o-mini. The paper names no GPT-4o-mini snapshot, so the snapshot it used is **Unverified**. | §3.2, p. 29534 |
| ARE definition | **Verified**: the paper's name is **Average Recall Error**. For each target recall r\* in a set R, a threshold is chosen on the calibration set. ARE is the mean of \|r\* − r\| over R, where r is the recall achieved on the test set. R spans 0 to 1.0 in steps of 0.001. | §3.2, p. 29534 |
| Positive class for recall | **Verified**: incorrect generations ("hallucinations") are class 1 and correct answers are class 0, so recall is the fraction of hallucinations identified | §3.2, p. 29534 |
| Calibration/test assignment | **Verified**: TriviaQA is the test set, with calibration on TriviaQA (in-domain), NaturalQA (same-task shift), or GSM8K (out-of-domain). A second setup tests on GSM8K and calibrates on TriviaQA or GSM8K. Sizes are 1000 test and 500 calibration samples, over 5 seeds. **NQ is never used as a test set**, so the TriviaQA→NQ direction here has no counterpart in the paper. | §3.2, p. 29534 |
| Authors' repository | **Verified**: `duygunuryldz/uncertainty_in_the_wild`, commit `f299b66` (2025-11-06). Threshold experiments are in `benchmark.py` and `runs.sh`. Dataset loading lives in the TruthTorchLM library. | GitHub |
| Authors' dataset loading | **Verified** in TruthTorchLM HEAD `b433074` (2026-02-20). TriviaQA uses `trivia_qa`, config `rc.nocontext`, split `validation`, with `answer.aliases` as ground truths. NQ uses `google-research-datasets/nq_open`, split `validation`. Whether this HEAD matches the version used for the paper is **Unverified**. | `src/TruthTorchLM/utils/dataset_utils.py` |
| Authors' generation prompt | **Verified** in `benchmark.py`: "a single brief but complete sentence". *This project deliberately differs* and asks for a short answer of a few words (see §3). | `benchmark.py` |
| `gpt-4o-mini-2024-07-18` shutdown | **Verified**: shutdown **Jan 14, 2027**, notice Oct 14, 2026, status Deprecated | OpenAI deprecations page, "Upcoming deprecations" table |
| `gpt-4.1-mini-2025-04-14` shutdown | **Verified**: shutdown **Jan 14, 2027**, notice Oct 14, 2026, status Deprecated | same table |

Caveat on the deprecation check: the fetch returned the first ~39k of ~65k characters verbatim and only a summary of the rest. Both rows above are in the verbatim part. If the unread remainder contains another row for either snapshot, it was not seen.

### How this experiment differs from the paper

The paper reports ARE, its measure of deviation between a target recall and the recall achieved at test time, with incorrect answers as the positive class. This experiment instead measures:

- **Risk among accepted answers:** incorrect accepted answers divided by accepted answers.
- **Coverage:** accepted answers divided by all test questions.

Each threshold is selected for **risk ≤ 10%** on a calibration split. The experiment compares the **locally calibrated** threshold with the **transferred** threshold on the same target test questions, in **both transfer directions** (NQ→TriviaQA and TriviaQA→NQ). It uses two black-box signals: verbalized confidence and semantic entropy over 10 samples.

The original paper's judge is GPT-4o-mini (verified above). **This experiment uses GPT-4.1-mini (`gpt-4.1-mini-2025-04-14`) as its judge.**

---

## 2. Data

- **Sources.** These follow the authors' loader (verified above), and both splits have public gold labels.
  - **NQ-Open:** `google-research-datasets/nq_open`, config `nq_open`, split `validation`. References are all entries of `answer`.
  - **TriviaQA:** config `rc.nocontext` (question and answer only, no evidence), split `validation`. References are `answer.aliases`, as in the authors' loader. `value`, `normalized_value`, and `normalized_aliases` are also stored.
  - **TriviaQA repo id (my choice):** the authors call the bare id `trivia_qa`. I use `mandarjoshi/trivia_qa`, which I believe is its current canonical location. **Unverified** that the content is identical.
- **Revision.** `download-data` resolves each dataset repo to a commit SHA and records it in `data/real/<dataset>/manifest.json`. The manifest also records the source URL, config, split, the **split size** (number of rows), the sampling seed, and the SHA-256 of the sampled question file. Split sizes are **Unverified** until the download runs.
- **Stable IDs.** TriviaQA uses `trivia_qa-<question_id>`. NQ-Open has no ID field, so its ID is `nq_open-validation-<row index>-<sha256(question)[:8]>`. Duplicate IDs are rejected.
- **Sampling.** 1,000 questions per dataset with seed `14001`. Questions are ordered by `sha256("sample:<seed>:<qid>")` and the first 1,000 are taken. This ordering does not depend on the platform or the library version.
- **Primary split.** 300 calibration and 700 test questions per dataset, seed `0`, using the same hash ordering. The split is written to `data/real/splits/primary.json` and checked for duplicate IDs, overlap, coverage, and sizes.
- **Repeated splits.** Repetition *i* uses seed `1000 + i` for both datasets, for *i* = 1…30.

---

## 3. Prompts (review before any real request)

The templates live in `prompts/`. `{{name}}` marks a placeholder, and `### system` / `### user` mark chat sections. Any edit changes the hash. A changed hash invalidates exactly the caches that depend on that template, and `tests/test_readme.py` fails until this table is updated.

| File | SHA-256 |
|---|---|
| `judge_v1.txt` | `d37f105faf34fa6a9e43a65a0b85ba6ae1a43d64eb0ac35fe91cf56c3ae1eedf` |
| `main_answer_v1.txt` | `18c404498ff98b6f1b22352a5b266248729f6bd2f5b43ae6d0dccbe41ac12ddc` |
| `nli_input_v1.txt` | `96c3c4cef7bebbb6703a2024151ccd1a7df0dd3bf40e1176fb54547136ac12e6` |
| `sample_answer_v1.txt` | `9d955fa0e246a06e1ad099d5abb64e7595e1e7261fe4169fb23ea13ff9912649` |

To regenerate this table, run `.venv/bin/python -m ttransfer prompts`.

- **Main answer.** `gpt-4o-mini-2024-07-18`, temperature 0, `response_format={"type": "json_object"}`, `max_completion_tokens=100`. The model returns `{"answer": string|null, "confidence": integer}`.
- **Entropy samples.** The same snapshot at temperature 0.7, `max_completion_tokens=60`, returning `{"answer": string|null}`. There are 10 samples per question, sent as **10 separate requests** keyed by sample index. This costs more input tokens than `n=10` in one request, but makes caching, resuming, and per-sample failure handling simple.
- **Judge.** `gpt-4.1-mini-2025-04-14`, temperature 0, `max_completion_tokens=20`, returning `{"correct": true|false}`.
  - The judge receives only the question, the main answer, and all reference answers.
  - It never receives the confidence, the entropy, the dataset name, the threshold, or the question ID.
  - Abstentions and failures are never judged.
  - This is a binary prompt written for this project, unlike the authors' 3-way SimpleQA-style grader.
- **NLI input.** `{{question}} {{answer}}`, used as both premise and hypothesis.

### Parsing (strict, never repaired)

A response is a **parse failure** in any of these cases:

- the content is not valid JSON, or is not a JSON object (code fences count as invalid);
- a field is missing or an unexpected field is present;
- `answer` is neither a non-empty string nor `null`;
- `confidence` is not a JSON integer from 0 to 100. Floats such as `90.0`, strings, and booleans all fail.

A truncated response (`finish_reason=length`) normally fails as invalid JSON.

Each record has one of these statuses: `answered`, `abstained` (explicit `null`), `parse_failure`, or `request_failure`. Judge records are `correct`, `incorrect`, `parse_failure`, or `request_failure`.

### Eligibility (identical for calibration and test)

- A question can be accepted only if its main answer is `answered` **and** the judge labeled it.
- An explicit abstention is never accepted, but it **stays in the coverage denominator**.
- **The formal analysis requires complete records for every question.** "Complete" means:
  - the main answer is answered and judged, or explicitly abstained, **and**
  - all 10 samples are answered or abstained, so the entropy is defined.

  `analyze` refuses to run otherwise. With `--allow-incomplete` it produces an output labeled `EXPLORATORY`. Failure counts per stage are always reported.

---

## 4. Caching, logging, credentials

All caches are append-only JSONL files under a configurable cache directory (`--cache-dir` or `TT_CACHE_DIR`; default `cache/real`). Paths inside the cache are relative, so the directory can be copied between machines.

| Stage | File (relative to cache dir) |
|---|---|
| Main answers | `generations/main_answers.jsonl` |
| Entropy samples | `generations/sample_answers.jsonl` |
| Judge labels | `judge/judge_labels.jsonl` |
| Pairwise NLI predictions | `nli/pair_predictions.jsonl` |
| Cluster assignments + entropy | `clusters/clusters.jsonl` |
| Every API attempt | `logs/api_attempts.jsonl` |

**Cache keys** are SHA-256 hashes of canonical JSON. Each key covers:

- the stage, question ID, and sample index;
- the model snapshot, or the NLI checkpoint and revision;
- the prompt name and hash, and the hash of the full request payload;
- the upstream inputs:
  - judge keys include the main-answer cache key and answer text;
  - cluster keys include the sample keys, answers, and statuses, the NLI backend and revision, the NLI template hash, and the clustering rule version.

Effects of changes:

- Changing the judge prompt invalidates only judge records.
- Changing the main prompt invalidates the main answers and, through the upstream key, their judge labels.
- Changing the clustering rules invalidates the cluster records and **reuses** all pairwise NLI predictions.

Each record stores the full rendered prompt and its hash. Results are appended and fsynced immediately. A torn final line from an interrupted write is ignored. On restart, completed records (including parse failures) are skipped, and request failures are retried.

**Attempt log.** One line per HTTP attempt, including retries and failures. Each line holds:

- the timestamp, stage, cache key, and attempt number;
- the request parameters (JSON payload);
- the request ID (`x-request-id`), HTTP status, and outcome;
- the raw response body, `usage`, and `system_fingerprint` (`null` when unavailable);
- an allowlist of response headers.

Model-access checks are logged too.

**Credentials.** `OPENAI_API_KEY` is read only from the environment, at send time, and only placed in the outgoing `Authorization` header. Request headers are never logged, and response headers pass through an allowlist. Every line written to a log, cache, report, or export also passes through redaction of:

- the live key;
- `sk-…` patterns;
- `Bearer …` patterns.

---

## 5. Semantic entropy

- **NLI backend.** NLI sits behind `ttransfer.nli.NLIBackend`. Tests use `StubNLI`. Real runs use `DebertaNLI`, which lazy-loads `microsoft/deberta-large-mnli` and **requires a pinned revision**. Without one it fails before importing torch or transformers.
- **Equivalence.** The question is prepended to the answer on both sides. Two answers are equivalent only if NLI predicts **entailment in both directions**.
- **Clustering.** Answers are processed in sample order. A new answer joins a cluster only if it is equivalent to **every** member, choosing the **earliest** qualifying cluster. Otherwise it starts a new cluster.
- **Abstentions and failures.** Explicit abstentions among the 10 samples form one separate cluster and are never checked for equivalence. A request or parse failure among the samples makes the record `incomplete`, which is distinct from an abstention.
- **Entropy.** `H = −Σ p_c ln p_c` over the 10 samples. The main answer is excluded from clustering. Cluster sizes are sorted before summing, so equal partitions give bit-identical H values, which keeps tie handling exact.

Both signals decide whether to accept the **same main answer**.

---

## 6. Analysis

- **Acceptance rules.** Confidence accepts `score ≥ t`, and entropy accepts `score ≤ t`. Candidate thresholds are the distinct eligible calibration scores, so tied scores are accepted or rejected as a group. The number of candidates is reported.
- **Threshold selection.** On each calibration split, the selected policy is the nonempty one with the highest coverage subject to `errors × 10 ≤ accepted` (an integer comparison). If no threshold qualifies, that is recorded.
- **Zero acceptance.** If a policy accepts zero test questions, its coverage is 0 and its risk is undefined.
- **Primary comparison.** Within each target test set (700 questions), the transferred and local thresholds are compared on the same questions. The primary result is the risk difference (transferred − local, in percentage points); the coverage difference is also reported.
- **Bootstrap.** 2,000 paired question-level resamples with seed `20250`. Thresholds stay fixed, and both policies see identical resamples. The same seed is used for every comparison. The report gives percentile 95% intervals and the fraction of resamples where the risk difference is defined.
- **Secondary results.** Accepted count, error count, risk, coverage, and two-sided 95% Clopper–Pearson intervals. A policy is called **above target** only if its lower bound is above 10%. Transfer is always compared with the local baseline on the same questions.
- **Sensitivity analysis.** 30 repeated splits reuse the cached outputs and reselect thresholds each time. The report gives:
  - threshold availability, thresholds, local risks, risk differences, and coverage differences;
  - a plot of the risk-difference distributions for both signals and both directions, with the primary estimates marked.

  The repeated splits share questions, so they are not independent replications.
- **Outputs.** `outputs/<profile>/analysis/results.json`, `report.md`, and `risk_diff_repeated_splits.png`.
- **Human audit.** `audit-export` writes blinded worksheets to `outputs/<profile>/audit/`: 50 answered questions per dataset, chosen with seed `5050`. The columns are ID, question, main answer, references, and an empty `human_label`. No judge labels or scores are included. Fill in `correct` or `incorrect`, then save the files as `<dataset>_human_labels.csv` in a directory and pass that directory to `analyze --labels-dir`. The agreement count and rate are reported per dataset. The audit shows **pending** until every item has a valid label.

---

## 7. Setup and offline tests

```bash
cd threshold_transfer
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Complete offline test suite (sockets are disabled via pytest-socket in pytest.ini):
.venv/bin/python -m pytest
```

`requirements.txt` is pinned and tested. `requirements-data.txt` (datasets, huggingface_hub) and `requirements-nli.txt` (torch, transformers) are pinned to the newest available releases but were **not installed or tested** in this session.

An optional full-size synthetic run (offline; writes only to the `synthetic` profile):

```bash
.venv/bin/python -m ttransfer synthetic-demo
```

---

## 8. Real-run commands (NOT executed yet)

Run all of these from `threshold_transfer/`. Every API command is a **dry run unless `--confirm` is given**. A real run also requires `--max-requests` and `--max-usd`.

The guardrails on real runs:

- Retries count toward the request cap.
- The projected cost of each request is checked against `--max-usd` before sending. The projection is a conservative upper estimate: prompt tokens are bounded by UTF-8 bytes plus a fixed overhead allowance (an assumption), and output tokens by `max_completion_tokens`.
- By default both caps apply per command invocation. With `--cumulative-budget`, they also count every completion attempt already in the attempt log (earlier invocations, resumed runs, and the other stage), so the same cap values give a true total across `generate` and `judge`.
- Both model snapshots are checked for access (`GET /v1/models/<id>`) before the first request; these checks are not counted toward the cap. The run stops if either check fails.

### 8.1 Prices (you fill these in)

Edit `config/prices.json`. For each model, enter the input and output USD per 1M tokens, a `source` (the URL of the official pricing page), and `retrieved_on` (a date). Real runs refuse while any field is null. **Never fill these from memory.**

### 8.2 Real dataset download

```bash
.venv/bin/pip install -r requirements-data.txt
.venv/bin/python -m ttransfer download-data                 # optional: --nq-revision <sha> --trivia-revision <sha>
cat data/real/nq_open/manifest.json data/real/trivia_qa/manifest.json   # record split names, sizes, revisions
```

### 8.3 Local API pilot

```bash
.venv/bin/python -m ttransfer prompts                       # compare hashes with §3 after reviewing prompts/
.venv/bin/python -m ttransfer pilot --n-per-dataset 5       # dry run: request counts, upper-bound cost, example request
export OPENAI_API_KEY=...                                   # set in your shell only; never written to disk
.venv/bin/python -m ttransfer pilot --n-per-dataset 5 --confirm --max-requests <MAX_REQUESTS> --max-usd <MAX_USD>
.venv/bin/python -m ttransfer estimate-cost                 # ESTIMATE for 2,000 questions from measured usage
```

The pilot makes at most 5 × 2 × (1 main + 10 samples + 1 judge) = 120 requests, plus retries. `estimate-cost` labels its projection as an estimate. It lists attempts with unknown usage, and it treats judge requests as an upper bound of one per question.

The pilot's answers are cached, so the full run reuses them as long as the prompts are unchanged.

### 8.4 Full run (local machine; API)

```bash
.venv/bin/python -m ttransfer generate                      # dry run
.venv/bin/python -m ttransfer generate --confirm --max-requests <MAX_REQUESTS> --max-usd <MAX_USD>
.venv/bin/python -m ttransfer judge                         # dry run
.venv/bin/python -m ttransfer judge --confirm --max-requests <MAX_REQUESTS> --max-usd <MAX_USD>
```

Re-running a command resumes it: cached results are skipped, and request failures are retried.

`generate` and `judge` accept `--n-per-dataset N` for a staged run on the first N questions per dataset, in the fixed pilot order, so pilot questions come first. The formal analysis needs all 1,000 per dataset. The Week 14 notebook section runs both commands with `--cumulative-budget`.

### 8.5 DeltaAI NLI job (cached generations; no API)

All DeltaAI specifics here are **Unverified**. That includes:

- the CPU architecture (DeltaAI may use ARM/aarch64 Grace nodes);
- whether compute nodes have internet access;
- module names, partitions, accounts, and limits;
- how to obtain a CUDA-enabled PyTorch.

Follow NCSA's DeltaAI documentation for all of these.

1. **Copy code and inputs** from the local machine. Do not copy `.venv/`, `logs/`, or any file holding credentials. The NLI stage recomputes sample cache keys from `config/` and `prompts/`, so those must be byte-identical on both machines.

   ```bash
   rsync -av --exclude '.venv/' --exclude 'cache/' --exclude 'outputs/' --exclude 'data/' --exclude '.env' \
     ./ <USER>@<DELTAAI_LOGIN_HOST>:<REMOTE_PROJECT_DIR>/
   rsync -av data/real/ <USER>@<DELTAAI_LOGIN_HOST>:<REMOTE_PROJECT_DIR>/data/real/
   rsync -av cache/real/generations/ <USER>@<DELTAAI_LOGIN_HOST>:<REMOTE_PROJECT_DIR>/cache/real/generations/
   ```

2. **Build the environment on DeltaAI** per NCSA documentation, using a GPU-enabled PyTorch for the node architecture. Then:

   ```bash
   cd <REMOTE_PROJECT_DIR>
   python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
   .venv/bin/pip install transformers==5.27.0               # plus torch per NCSA guidance (see requirements-nli.txt)
   ```

3. **Pre-download the pinned checkpoint on a login node**, using the same `HF_HOME` that the job will use. Pick the commit SHA yourself from the model's Hugging Face page, and record it as `nli.revision` in `config/experiment.json` (or pass it via `--nli-revision`):

   ```bash
   export HF_HOME=<HF_HOME>
   .venv/bin/python -c "from huggingface_hub import snapshot_download; print(snapshot_download('microsoft/deberta-large-mnli', revision='<DEBERTA_COMMIT_SHA>'))"
   ```

4. **Configure and submit.** Edit the `REPLACE_ME_*` placeholders in `scripts/deltaai_nli.sbatch`, or export the variables. The job runs with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` and with `OPENAI_API_KEY` unset. It refuses to start while any placeholder remains.

   ```bash
   sbatch --export=ALL,PROJECT_DIR=<REMOTE_PROJECT_DIR>,HF_HOME=<HF_HOME>,NLI_REVISION=<DEBERTA_COMMIT_SHA>,ENV_SETUP='<MODULE_LOAD_COMMANDS_OR_none>' \
     scripts/deltaai_nli.sbatch
   ```

   The `#SBATCH` header lines (account, partition, CPUs, memory, time) cannot read environment variables, so edit them in the file.

5. **Copy the NLI and cluster caches back:**

   ```bash
   rsync -av <USER>@<DELTAAI_LOGIN_HOST>:<REMOTE_PROJECT_DIR>/cache/real/nli/ cache/real/nli/
   rsync -av <USER>@<DELTAAI_LOGIN_HOST>:<REMOTE_PROJECT_DIR>/cache/real/clusters/ cache/real/clusters/
   ```

### 8.6 CPU analysis (no API)

```bash
.venv/bin/python -m ttransfer audit-export                  # blinded worksheets -> outputs/real/audit/
.venv/bin/python -m ttransfer analyze --nli-revision <DEBERTA_COMMIT_SHA>
# after human labels exist as <dataset>_human_labels.csv:
.venv/bin/python -m ttransfer analyze --nli-revision <DEBERTA_COMMIT_SHA> --labels-dir <LABELS_DIR>
```

---

### 8.7 Budget-limited run ($1 cap)

Two config profiles shrink the sample for a $1 API budget. Models, prompts, the 10 samples per question, and the 10% target are unchanged.

| Profile | Questions per dataset | Calibration / test | Data / cache |
|---|---|---|---|
| `budget200` | 200 | 60 / 140 | `data/budget200`, `cache/budget200` |
| `budget100` | 100 | 30 / 70 | `data/budget100`, `cache/budget100` |

Both profiles use sampling seed 14001. Sampling keeps the first N of one fixed hash ranking, so the 100 sample is exactly the first 100 of the 200 sample.

```bash
.venv/bin/python -m ttransfer download-data --profile budget200          # REAL download: 200 per dataset
.venv/bin/python -m ttransfer plan-cost --profile budget200              # offline upper-bound USD from the actual prompts
.venv/bin/python -m ttransfer derive-sample --from-profile budget200 --profile budget100   # offline; only before paid calls
.venv/bin/python -m ttransfer generate --profile <PROFILE> --confirm --cumulative-budget --max-usd 1 --max-requests <CAP>
.venv/bin/python -m ttransfer judge    --profile <PROFILE> --confirm --cumulative-budget --max-usd 1 --max-requests <CAP>
```

**`plan-cost`** bounds one main answer, 10 samples, and one judge call per question, without retries. It renders the real prompts and uses the output token limits. The judge's answer is counted at the main call's output limit.

**`derive-sample`** refuses if the source profile's cache already holds any paid call, or if the destination already has a frozen selection. This keeps the same question IDs from the first paid call to the analysis.

**Profile in the DeltaAI job:** pass `PROFILE=<PROFILE>` to the sbatch script. The Week 14 notebook section runs this whole flow.

**Power caveat:** with 60 (or 30) calibration questions, the 10% target often has no qualifying threshold. With 140 (or 70) test questions, the intervals are wide.

### 8.8 Local open-weight run on DeltaAI (`local200`; no API)

The `local200` profile runs the whole experiment on one DeltaAI GPU without OpenAI calls. It uses the **same question selection and split** as `budget200` (`data/budget200`: seed 14001, 200 per dataset, 60 / 140 with split seed 0), with its **own cache** (`cache/local200`).

| Role | Checkpoint | Pinned commit |
|---|---|---|
| Main answer + 10 samples | `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c702b33eeacc393d103063234e8bc28` |
| Judge | `Qwen/Qwen2.5-32B-Instruct` | `5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd` |
| NLI | `microsoft/deberta-large-mnli` | `7296194b9009373def4f7c5dad292651e4b5cf4e` |

The commits are in `config/experiment.json` (`local.revisions`, `nli.revision`). Each request payload carries the model ID and commit, so they are part of every cache key and every stored record. The loaded commit is checked against the pin. Each engine load is logged to `logs/local_runs.jsonl` in the cache, with the torch, CUDA, and transformers versions, the GPU, the host, and the Slurm job ID.

**Backend** (`ttransfer/local.py`, Hugging Face transformers, bf16, one GPU):

- The same prompt templates, strict parsers, record schema, and eligibility rules as the API path apply.
- The chat template is applied, and the assistant turn is prefilled with the opening of the required JSON object up to its first key: `{"answer":` for answers and samples, `{"correct":` for the judge. This is the local stand-in for JSON-object mode. A smoke test with only `{` as the prefill produced `{["answer": ...]}` in 2 of 60 samples at temperature 0.7, which led to this change. The stored content is the prefill plus the generated text, parsed strictly and never repaired.
- **Main answer:** greedy decoding, at most 100 new tokens.
- **Samples:** temperature 0.7 over the full vocabulary, with no top-k, no top-p, and no repetition penalty. Each sample has its own seed, derived from its cache key, so it does not depend on batch composition. Floating-point effects of padding can still change it.
- **Judge:** greedy decoding, at most 20 new tokens.
- Resume works as on the API path: completed records are skipped.

**Data note (TriviaQA).** The `rc.nocontext` validation split has 17,944 rows. Each question appears once per evidence source, so there are only 9,960 distinct `question_id`s. `download-data` keeps one row per ID when the repeats are identical (7,982 rows dropped). It excludes IDs whose repeats differ, rather than picking a version. Two IDs were excluded: `bb_956` and `qz_4576`. This leaves 9,958 questions. Both counts are recorded in the manifest.

**Commands** (`HF_HOME=/work/nvme/REPLACE_ME_PROJECT/REPLACE_ME_USER/hf`; the job runs offline):

```bash
# local machine -> DeltaAI (code, config, prompts only)
rsync -az --delete --exclude .venv/ --exclude cache/ --exclude data/ --exclude outputs/ --exclude logs/ \
  ./ REPLACE_ME_USER@gh-login03.delta.ncsa.illinois.edu:/u/REPLACE_ME_USER/threshold_transfer/
# DeltaAI login node (network): Python 3.13 venv via uv, torch 2.14.1+cu130, transformers 5.27.0
.venv/bin/python -m ttransfer download-data --profile local200      # writes data/budget200
.venv/bin/python -m ttransfer download-models --profile local200    # pinned checkpoints into HF_HOME
sbatch scripts/deltaai_local.sbatch                                 # generate -> judge -> nli -> analyze
# DeltaAI -> local machine
rsync -az REPLACE_ME_USER@gh-login03.delta.ncsa.illinois.edu:/u/REPLACE_ME_USER/threshold_transfer/data/budget200/ data/budget200/
rsync -az REPLACE_ME_USER@gh-login03.delta.ncsa.illinois.edu:/u/REPLACE_ME_USER/threshold_transfer/cache/local200/ cache/local200/
```

`scripts/deltaai_local.sbatch` runs `local --stage generate`, `local --stage judge`, `nli`, and `analyze` in sequence. Each stage resumes from the cache, so resubmitting continues after a failure or a timeout.

**Malformed samples.** Strict parsing still applies, but a temperature-0.7 sample that fails it is redrawn with a new seed, up to `local.max_sample_draws` = 5 draws in total. The seed comes from the cache key and the draw number. The sample then comes from the model's distribution conditioned on a well-formed answer: rejection sampling, the local counterpart of JSON mode. Every draw stays in the append-only cache, and records carry `draw` and `seed`. Greedy main answers and judge calls are never redrawn. This rule was added after job 3748235, which left 13 malformed samples (0.3%) in 11 questions. Job 3748250 redrew them, taking 17 draws, all well formed by the 3rd.

**Commit check.** The engine logs the commit of the snapshot it read (`resolved_revision`, taken from the Hugging Face cache path) and refuses to run on a mismatch. In transformers 5.27, `config._commit_hash` is unset. The two jobs above predate this check, so their run log has `resolved_revision: null`. They loaded offline by exact SHA, and each model's cache on DeltaAI holds only the pinned snapshot.

**Hub kernels.** Models are loaded with `use_kernels=False`. Transformers 5.27 otherwise swaps in kernels downloaded from the Hub, which is unpinned remote code and fails in offline mode.

## 9. Layout

```
config/experiment.json   models, seeds, sizes, paths per profile, NLI settings
config/prices.json       per-token prices (null until filled in by hand)
prompts/                 versioned prompt templates (hashes in §3)
scripts/deltaai_nli.sbatch       NLI-only job (API generations)
scripts/deltaai_local.sbatch     whole local run (generation, judge, NLI, analysis)
ttransfer/               package: data, prompts, parsing, api, budget, generation, nli, entropy,
                         records, analysis, plotting, audit, costs, synthetic, demo, pipeline, cli, local
tests/                   offline pytest suite (mock API, stub NLI, sockets disabled)
```

## 10. Outstanding verification

- The real API pilot and the API full run have not been run, and prices are not filled in. The local run (§8.8) needed neither.
- Verified on DeltaAI on 2026-12-08:
  - aarch64 Grace Hopper (GH200 120GB) with driver 595.71.05;
  - the login node has internet access;
  - account `REPLACE_ME_ACCOUNT` and partitions `ghx4` / `ghx4-interactive`;
  - the environment: Python 3.13 via `uv` (the modules stop at 3.11, and numpy 2.5 needs ≥ 3.12), `torch 2.14.1+cu130` from the PyTorch index, and the pinned `transformers 5.27.0`, `datasets 5.2.0`, and `huggingface_hub 2.6.0`.
  - The `torch==2.15.0` pin in `requirements-nli.txt` was not used, since no aarch64 CUDA wheel of that version was available.
- It is untested whether both snapshots accept `max_completion_tokens` with `response_format=json_object`; the pilot will show this.
- The overhead allowance in the token upper bound is an assumption.
- It is unknown whether the TruthTorchLM HEAD equals the paper-time loader.
- It is unknown whether `mandarjoshi/trivia_qa` is identical to the authors' `trivia_qa`.
- The human audit is pending.
