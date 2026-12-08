#!/bin/bash
# DeltaAI single-GPU job: NLI (microsoft/deberta-large-mnli) + semantic entropy from CACHED generations.
#
# No OpenAI access: OPENAI_API_KEY is unset below and this stage never constructs an API client.
# Compute nodes may lack internet access (Unverified), so the job runs with Hugging Face offline mode.
# Pre-download the pinned checkpoint on a login node first (see README, "DeltaAI NLI job").
#
# Every value written as REPLACE_ME_* is a placeholder. Real DeltaAI account, partition, and limits are
# NOT known here; take them from NCSA's DeltaAI documentation and your allocation. The job refuses to
# start while any REPLACE_ME_* placeholder remains in the settings it uses.
#
#SBATCH --account=REPLACE_ME_ACCOUNT
#SBATCH --job-name=tt-nli
#SBATCH --account=REPLACE_ME_ACCOUNT
#SBATCH --partition=REPLACE_ME_GPU_PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=REPLACE_ME_CPUS
#SBATCH --gpus-per-node=1
#SBATCH --mem=REPLACE_ME_MEM
#SBATCH --time=REPLACE_ME_HH:MM:SS
#SBATCH --output=tt-nli-%j.out
#SBATCH --error=tt-nli-%j.err

set -euo pipefail

# ---- configurable settings (override by exporting before sbatch, e.g. sbatch --export=ALL,...) ----
PROJECT_DIR="${PROJECT_DIR:-REPLACE_ME_PROJECT_DIR}"          # copy of threshold_transfer/ on DeltaAI
PROFILE="${PROFILE:-real}"                                    # config profile: real | budget200 | budget100
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv}"                  # environment built per README / NCSA docs
ENV_SETUP="${ENV_SETUP:-REPLACE_ME_ENV_SETUP_COMMAND}"        # e.g. module loads from NCSA docs; "none" to skip
HF_HOME="${HF_HOME:-REPLACE_ME_HF_HOME}"                     # same HF_HOME used for the login-node download
NLI_REVISION="${NLI_REVISION:-REPLACE_ME_DEBERTA_COMMIT_SHA}" # pinned commit of microsoft/deberta-large-mnli
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data/${PROFILE}}"
CACHE_DIR="${CACHE_DIR:-${PROJECT_DIR}/cache/${PROFILE}}"
NLI_BATCH_SIZE="${NLI_BATCH_SIZE:-64}"
NLI_DEVICE="${NLI_DEVICE:-cuda}"

for v in PROJECT_DIR ENV_SETUP HF_HOME NLI_REVISION DATA_DIR CACHE_DIR; do
  case "${!v}" in
    *REPLACE_ME*) echo "ERROR: $v is still a placeholder (${!v}); edit the script or export $v" >&2; exit 2 ;;
  esac
done

# ---- no credentials, no network ----
unset OPENAI_API_KEY OPENAI_ORG_ID OPENAI_PROJECT_ID || true
export HF_HOME
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

if [ "${ENV_SETUP}" != "none" ]; then
  eval "${ENV_SETUP}"
fi
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

cd "${PROJECT_DIR}"
test -d "${CACHE_DIR}/generations" || { echo "ERROR: no cached generations in ${CACHE_DIR}/generations" >&2; exit 3; }
test -f "${DATA_DIR}/splits/primary.json" || { echo "ERROR: no data in ${DATA_DIR}" >&2; exit 3; }

echo "host=$(hostname) arch=$(uname -m) start=$(date -u +%FT%TZ)"
nvidia-smi || true
python -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__)"

python -m ttransfer nli \
  --profile "${PROFILE}" \
  --data-dir "${DATA_DIR}" \
  --cache-dir "${CACHE_DIR}" \
  --nli-backend deberta \
  --nli-revision "${NLI_REVISION}" \
  --device "${NLI_DEVICE}" \
  --batch-size "${NLI_BATCH_SIZE}"

echo "done=$(date -u +%FT%TZ)"
