#!/usr/bin/env bash
#SBATCH --gres=gpu:1
#SBATCH --output=${GSTEER_ROOT:-.}/logs/train-grpo-%j.out
#SBATCH --error=${GSTEER_ROOT:-.}/logs/train-grpo-%j.out

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/lib.sh"

usage() {
  echo "Usage: bash scripts/train_grpo.sh [all|epoch1|epoch2]"
}

PHASE="${1:-${PHASE:-epoch2}}"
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

BALANCED_DIR="${BALANCED_DIR:-${GSTEER_ROOT}/balanced}"
ADAPTER_DIR="${ADAPTER_DIR:-${BALANCED_DIR}/adapter}"
ONLINE_STATE_ROOT="${ONLINE_STATE_ROOT:-${BALANCED_DIR}/online_grpo_memory}"
TEST_SPLIT="${TEST_SPLIT:-${GSTEER_ROOT}/splits/test_split_id_balanced.csv}"
USER_SIM_BASE_URL="${USER_SIM_BASE_URL:-http://localhost:8001/v1}"
MEMORY_UPDATE_MODE="${MEMORY_UPDATE_MODE:-judge}"
MEMORY_JUDGE_BASE_URL="${MEMORY_JUDGE_BASE_URL:-${USER_SIM_BASE_URL}}"

has_checkpoint() {
  compgen -G "$1/checkpoint-*" >/dev/null
}

run_epoch() {
  local epoch="$1"
  local run_id="${ONLINE_RUN_ID:-grpo-sft-epoch${epoch}-${SLURM_JOB_ID:-local}}"
  local online_state_dir="${ONLINE_STATE_DIR:-${ONLINE_STATE_ROOT}/${run_id}}"
  local online_memory_jsonl="${ONLINE_MEMORY_JSONL:-${online_state_dir}/memory/online_memory.jsonl}"
  local online_memory_by_user_dir="${ONLINE_MEMORY_BY_USER_DIR:-${online_state_dir}/memory/by_user}"
  local online_profile_jsonl="${ONLINE_PROFILE_JSONL:-${online_state_dir}/profiles/online_profiles.jsonl}"
  local online_profile_latest_jsonl="${ONLINE_PROFILE_LATEST_JSONL:-${online_state_dir}/profiles/online_profiles_latest.jsonl}"
  local adapter_model="${ADAPTER_MODEL:-${ADAPTER_DIR}/qwen3-8b-lora-agent-sft-epoch${epoch}}"
  local output_dir="${OUTPUT_DIR:-${ADAPTER_DIR}/qwen3-8b-lora-agent-grpo-from-sft-epoch${epoch}}"
  local resume_value="${RESUME_FROM_CHECKPOINT:-}"
  if [[ -z "${resume_value}" ]] && [[ -d "${output_dir}" ]] && has_checkpoint "${output_dir}"; then
    resume_value=auto
  fi

  EXTRA_ARGS=()
  gsteer_add_opt TARGET_DIR --target-dir
  gsteer_add_opt PERSONA_FILE --persona-file
  gsteer_add_opt AGENT_PROMPT --agent-prompt
  gsteer_add_opt USER_SIM_PROMPT --user-sim-prompt
  gsteer_add_opt MEMORY_UPDATE_PROMPT --memory-update-prompt
  gsteer_add_opt TEST_SPLIT --test-split
  gsteer_add_opt SPLIT --split
  gsteer_add_opt INSTANCE_IDS --instance-ids
  gsteer_add_opt INSTANCE_ID --instance-id
  gsteer_add_opt SAMPLE_K --sample-k
  gsteer_add_opt NUM_GENERATIONS --num-generations
  gsteer_add_opt MAX_STEP_INDEX --max-step-index
  gsteer_add_opt LR --lr
  gsteer_add_opt CLIP_EPS --clip-eps
  gsteer_add_opt GRAD_CLIP --grad-clip
  gsteer_add_opt REWARD_EMBED_MODEL --reward-embed-model
  gsteer_add_opt REWARD_EMBED_DEVICE --reward-embed-device
  gsteer_add_opt ALPHA_ALIGN --alpha-align
  gsteer_add_opt BETA_FP --beta-fp
  gsteer_add_flag SHUFFLE --shuffle
  gsteer_add_flag INIT_LORA --init-lora
  gsteer_add_flag INCLUDE_SAME_INSTANCE_MEMORY --include-same-instance-memory

  GRPO_CMD=(
    "${GSTEER_ROOT}/codes/train_agent_grpo.py"
    --adapter-model "${adapter_model}"
    --user-sim-base-url "${USER_SIM_BASE_URL}"
    --memory-update-mode "${MEMORY_UPDATE_MODE}"
    --memory-judge-base-url "${MEMORY_JUDGE_BASE_URL}"
    --seed "${SEED:-42}"
    --temperature "${AGENT_TEMPERATURE:-0.8}"
    --top-p "${AGENT_TOP_P:-0.95}"
    --user-sim-temperature "${USER_SIM_TEMPERATURE:-0.7}"
    --user-sim-top-p "${USER_SIM_TOP_P:-1.0}"
    --max-steps "${MAX_STEPS:-210}"
    --save-steps "${SAVE_STEPS:-2}"
    --agent-max-new-tokens "${AGENT_MAX_NEW_TOKENS:-768}"
    --max-agent-retries "${MAX_AGENT_RETRIES:-2}"
    --trace-jsonl "${online_state_dir}/trace.jsonl"
    --online-state-dir "${online_state_dir}"
    --online-memory-jsonl "${online_memory_jsonl}"
    --online-memory-by-user-dir "${online_memory_by_user_dir}"
    --online-profile-jsonl "${online_profile_jsonl}"
    --online-profile-latest-jsonl "${online_profile_latest_jsonl}"
    --online-run-id "${run_id}"
    --output-dir "${output_dir}"
    "${EXTRA_ARGS[@]}"
  )
  if [[ -n "${resume_value}" ]]; then
    GRPO_CMD+=(--resume-from-checkpoint "${resume_value}")
  fi
  if [[ -n "${WANDB_PROJECT:-}" ]]; then
    GRPO_CMD+=(--wandb-project "${WANDB_PROJECT}")
    GRPO_CMD+=(--wandb-run-name "${WANDB_NAME:-qwen3-8b-grpo-sft${epoch}-${SLURM_JOB_ID:-local}}")
  fi
  if [[ "${LOAD_IN_4BIT:-1}" != "0" ]]; then
    GRPO_CMD+=(--load-in-4bit)
  fi
  if gsteer_bool_env DRY_RUN; then
    GRPO_CMD+=(--dry-run)
  fi
  if gsteer_bool_env MOCK_BACKENDS; then
    GRPO_CMD+=(--mock-backends)
  fi
  python -u "${GRPO_CMD[@]}"
}

case "${PHASE}" in
  all) run_epoch 1; run_epoch 2 ;;
  epoch1) run_epoch 1 ;;
  epoch2) run_epoch 2 ;;
esac
