#!/usr/bin/env bash
#SBATCH --gres=gpu:4
#SBATCH --output=${GSTEER_ROOT:-.}/logs/train-sft-%j.out
#SBATCH --error=${GSTEER_ROOT:-.}/logs/train-sft-%j.out

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/lib.sh"

usage() {
  echo "Usage: bash scripts/train_sft.sh [all|epoch1|epoch2]"
}

PHASE="${1:-${PHASE:-all}}"
case "${PHASE}" in
  -h|--help) usage; exit 0 ;;
  all|epoch1|epoch2) shift || true ;;
  *) usage >&2; exit 2 ;;
esac
if (($#)); then
  echo "Unexpected arguments: $*" >&2
  usage >&2
  exit 2
fi

gsteer_activate_conda
gsteer_cd_root
gsteer_setup_model_cache
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export REPORT_TO="${REPORT_TO:-none}"

BALANCED_DIR="${BALANCED_DIR:-${GSTEER_ROOT}/balanced}"
ADAPTER_DIR="${ADAPTER_DIR:-${BALANCED_DIR}/adapter}"
TEST_SPLIT="${TEST_SPLIT:-${GSTEER_ROOT}/splits/test_split_id_balanced.csv}"
EPOCH1_DIR="${EPOCH1_DIR:-${ADAPTER_DIR}/qwen3-8b-lora-agent-sft-epoch1}"
EPOCH2_DIR="${EPOCH2_DIR:-${ADAPTER_DIR}/qwen3-8b-lora-agent-sft-epoch2}"
mkdir -p "${ADAPTER_DIR}"

has_checkpoint() {
  compgen -G "$1/checkpoint-*" >/dev/null
}

train_one() {
  local output_dir="$1"
  local train_epochs="$2"
  local save_total_limit="$3"
  local max_length="$4"
  local resume_value="$5"

  local num_gpus
  num_gpus="$(gsteer_infer_num_gpus)"
  export NUM_GPUS="${num_gpus}"
  if [[ "${NUM_GPUS}" -le 1 && "${CUDA_VISIBLE_DEVICES:-}" == *,* ]]; then
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}"
  fi

  TRAIN_CMD=(
    "${GSTEER_ROOT}/codes/train_agent_sft.py"
    --base-model "${BASE_MODEL:-Qwen/Qwen3-8B}"
    --data-dir "${DATA_DIR:-${BALANCED_DIR}/offline_sft_input}"
    --split "${SPLIT:-train}"
    --test-split "${TEST_SPLIT}"
    --prompt-path "${PROMPT_PATH:-${GSTEER_ROOT}/prompts/4_agent.jinja2}"
    --output-dir "${output_dir}"
    --max-examples "${MAX_EXAMPLES:--1}"
    --epochs "${train_epochs}"
    --lr "${LR:-2e-4}"
    --batch-size "${BATCH_SIZE:-2}"
    --grad-accum "${GRAD_ACCUM:-8}"
    --max-length "${max_length}"
    --save-strategy "${SAVE_STRATEGY:-steps}"
    --save-steps "${SAVE_STEPS:-100}"
    --save-total-limit "${save_total_limit}"
    --logging-steps "${LOGGING_STEPS:-10}"
    --seed "${SEED:-42}"
  )
  if [[ -n "${resume_value}" ]]; then
    TRAIN_CMD+=(--resume-from-checkpoint "${resume_value}")
  fi
  if [[ "${LOAD_IN_4BIT:-1}" != "0" ]]; then
    TRAIN_CMD+=(--load-in-4bit)
  fi
  if gsteer_bool_env DRY_RUN; then
    TRAIN_CMD+=(--dry-run)
  fi
  if [[ "${NUM_GPUS}" -gt 1 ]]; then
    torchrun --standalone --nproc_per_node "${NUM_GPUS}" "${TRAIN_CMD[@]}"
  else
    python -u "${TRAIN_CMD[@]}"
  fi
}

run_epoch1() {
  local resume_value="${RESUME_FROM_CHECKPOINT:-}"
  if [[ -z "${resume_value}" ]] && [[ -d "${EPOCH1_DIR}" ]] && has_checkpoint "${EPOCH1_DIR}"; then
    resume_value=auto
  fi
  if [[ -e "${EPOCH1_DIR}" && -z "${resume_value}" ]] && ! gsteer_bool_env DRY_RUN; then
    echo "EPOCH1_DIR already exists but has no checkpoint: ${EPOCH1_DIR}" >&2
    exit 1
  fi
  WANDB_NAME="${WANDB_NAME:-qwen3-8b-lora-agent-sft-balanced-epoch1-${SLURM_JOB_ID:-local}}" \
    train_one "${EPOCH1_DIR}" "${SFT_EPOCH1_EPOCHS:-1}" "${SFT_EPOCH1_SAVE_TOTAL_LIMIT:-5}" "${SFT_EPOCH1_MAX_LENGTH:-4096}" "${resume_value}"
  echo "Epoch1 output: ${EPOCH1_DIR}"
}

run_epoch2() {
  local resume_value="${RESUME_FROM_CHECKPOINT:-}"
  if [[ -z "${resume_value}" ]] && ! gsteer_bool_env DRY_RUN; then
    if [[ -d "${EPOCH2_DIR}" ]] && has_checkpoint "${EPOCH2_DIR}"; then
      resume_value=auto
    else
      if [[ -e "${EPOCH2_DIR}" ]]; then
        echo "EPOCH2_DIR already exists but has no checkpoint: ${EPOCH2_DIR}" >&2
        exit 1
      fi
      if [[ ! -d "${EPOCH1_DIR}" ]] || ! has_checkpoint "${EPOCH1_DIR}"; then
        echo "Missing resumable EPOCH1_DIR: ${EPOCH1_DIR}" >&2
        exit 1
      fi
      cp -a "${EPOCH1_DIR}" "${EPOCH2_DIR}"
      resume_value=auto
    fi
  fi
  WANDB_NAME="${WANDB_NAME:-qwen3-8b-lora-agent-sft-balanced-epoch2-${SLURM_JOB_ID:-local}}" \
    train_one "${EPOCH2_DIR}" "${SFT_EPOCH2_EPOCHS:-2}" "${SFT_EPOCH2_SAVE_TOTAL_LIMIT:-10}" "${SFT_EPOCH2_MAX_LENGTH:-4608}" "${resume_value}"
  echo "Epoch2 output: ${EPOCH2_DIR}"
}

case "${PHASE}" in
  all) run_epoch1; RESUME_FROM_CHECKPOINT="${RESUME_FROM_CHECKPOINT:-}" run_epoch2 ;;
  epoch1) run_epoch1 ;;
  epoch2) run_epoch2 ;;
esac
