#!/bin/bash
# DeltaAI single-GPU job for the whole real experiment without any API: local generation (main answer +
# 10 samples), local judging, DeBERTa NLI + semantic entropy, and the formal analysis.
#
# Every stage resumes from the profile's cache: completed records are skipped, so resubmitting the job
# after a failure or timeout continues where it stopped. Datasets and the pinned checkpoints must be
# downloaded first on a login node (`download-data` and `download-models`); the job runs offline.
#
#SBATCH --job-name=tt-local
#SBATCH --account=REPLACE_ME_ACCOUNT
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --mem=128g
#SBATCH --time=02:00:00
#SBATCH --output=logs/tt-local-%j.out
#SBATCH --error=logs/tt-local-%j.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/u/REPLACE_ME_USER/threshold_transfer}"
PROFILE="${PROFILE:-local200}"
HF_HOME="${HF_HOME:-/work/nvme/REPLACE_ME_PROJECT/REPLACE_ME_USER/hf}"
BATCH_SIZE="${BATCH_SIZE:-32}"
JUDGE_BATCH_SIZE="${JUDGE_BATCH_SIZE:-16}"
NLI_BATCH_SIZE="${NLI_BATCH_SIZE:-64}"

# ---- no credentials, no network ----
unset OPENAI_API_KEY OPENAI_ORG_ID OPENAI_PROJECT_ID || true
export HF_HOME HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1

cd "${PROJECT_DIR}"
PY="${PROJECT_DIR}/.venv/bin/python"
echo "job=${SLURM_JOB_ID:-none} host=$(hostname) arch=$(uname -m) profile=${PROFILE} start=$(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"${PY}" -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.is_available(), 'transformers', transformers.__version__)"

stage() { echo "=== $* ($(date -u +%FT%TZ))"; "${PY}" -m ttransfer "$@" --profile "${PROFILE}"; }

stage local --stage generate --batch-size "${BATCH_SIZE}"
stage local --stage judge --batch-size "${JUDGE_BATCH_SIZE}"
stage nli --nli-backend deberta --device cuda --batch-size "${NLI_BATCH_SIZE}"
stage analyze --nli-backend deberta

echo "done=$(date -u +%FT%TZ)"
