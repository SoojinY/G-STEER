#!/usr/bin/env bash
#SBATCH --gres=gpu:4
#SBATCH --output=${GSTEER_ROOT:-.}/logs/build-training-data-%j.out
#SBATCH --error=${GSTEER_ROOT:-.}/logs/build-training-data-%j.out

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/lib.sh"

usage() {
  echo "Usage: bash scripts/build_training_data.sh [all|persona|render|memory|rollouts|slot-jsonl|slot-faiss|slot-memory|sft-input]"
}

STEP="${1:-${STEP:-all}}"
case "${STEP}" in
  -h|--help) usage; exit 0 ;;
  all|persona|render|memory|rollouts|slot-jsonl|slot-faiss|slot-memory|sft-input) shift || true ;;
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

BALANCED_DIR="${BALANCED_DIR:-${GSTEER_ROOT}/balanced}"
TARGET_DIR="${TARGET_DIR:-${GSTEER_ROOT}/data/elicitation_targets_valid}"
RENDERING_DIR="${RENDERING_DIR:-${GSTEER_ROOT}/data/offline_target_renderings}"
RENDERING_FILE="${RENDERING_FILE:-${RENDERING_DIR}/valid_target_renderings.jsonl}"
TRAJECTORY_DIR="${TRAJECTORY_DIR:-${GSTEER_ROOT}/data/intent_elicitation_trajectories}"
ROLLOUT_DIR="${ROLLOUT_DIR:-${GSTEER_ROOT}/data/offline_sft_rollouts}"
SLOT_MEMORY_DIR="${SLOT_MEMORY_DIR:-${BALANCED_DIR}/offline_sft_slot_memory}"
FAISS_DIR="${FAISS_DIR:-${SLOT_MEMORY_DIR}/faiss_by_user}"

run_persona() {
  gsteer_require_openai_key
  EXTRA_ARGS=()
  gsteer_add_flag DRY_RUN --dry-run
  gsteer_add_flag WRITE_DRY_RUN_REQUESTS --write-dry-run-requests
  if [[ -z "${PERSONA_FILE:-}" && -z "${PDR_ROOT:-}" ]]; then
    echo "ERROR: Set PERSONA_FILE or PDR_ROOT pointing to a local PDR-Bench checkout." >&2
    exit 1
  fi
  local default_persona_file="${PDR_ROOT:-}/data/persona_data/personas_en.jsonl"
  python -u "${GSTEER_ROOT}/codes/build_user_persona_per_instance.py" \
    --target-dir "${TARGET_DIR}" \
    --persona-file "${PERSONA_FILE:-${default_persona_file}}" \
    --prompt "${PERSONA_PROMPT:-${GSTEER_ROOT}/prompts/5_1_user_persona_per_instance.jinja2}" \
    --output-file "${PERSONA_OUTPUT_FILE:-${GSTEER_ROOT}/data/user_persona_per_instance.jsonl}" \
    --model "${GPT_MODEL:-gpt-5.4}" \
    --max-output-tokens "${PERSONA_MAX_OUTPUT_TOKENS:-1024}" \
    --temperature "${PERSONA_TEMPERATURE:-0.7}" \
    --top-p "${PERSONA_TOP_P:-1.0}" \
    --max-retries "${PERSONA_MAX_RETRIES:-10}" \
    --batch \
    --batch-completion-window "${BATCH_COMPLETION_WINDOW:-24h}" \
    --batch-poll-interval "${BATCH_POLL_INTERVAL:-60}" \
    --batch-chunk-size "${PERSONA_BATCH_CHUNK_SIZE:-100}" \
    "${EXTRA_ARGS[@]}"
}

run_render() {
  EXTRA_ARGS=()
  gsteer_add_opt INSTANCE_IDS --instance-ids
  gsteer_add_opt OUTPUT_FILE --output-file
  gsteer_add_flag DRY_RUN --dry-run
  gsteer_add_flag OVERWRITE --overwrite
  python -u "${GSTEER_ROOT}/codes/rendering.py" \
    --target-dir "${TARGET_DIR}" \
    --prompt "${RENDERING_PROMPT:-${GSTEER_ROOT}/prompts/3-1_offline_train_data_rendering.jinja2}" \
    --output-dir "${RENDERING_DIR}" \
    --model-path "${MODEL_PATH:-Qwen/Qwen3-32B}" \
    --model-cache-dir "${MODEL_CACHE_DIR}" \
    --device-map "${DEVICE_MAP:-auto}" \
    --sample-k "${SAMPLE_K:--1}" \
    --max-new-tokens "${RENDER_MAX_NEW_TOKENS:-${MAX_NEW_TOKENS:-2048}}" \
    --temperature "${RENDER_TEMPERATURE:-0.7}" \
    --top-p "${RENDER_TOP_P:-1.0}" \
    --max-retries "${RENDER_MAX_RETRIES:-2}" \
    "${EXTRA_ARGS[@]}"
}

run_memory() {
  gsteer_require_openai_key
  EXTRA_ARGS=()
  gsteer_add_flag OVERWRITE --overwrite
  gsteer_add_flag DRY_RUN --dry-run
  gsteer_add_flag WRITE_DRY_RUN_REQUESTS --write-dry-run-requests
  gsteer_add_opt USER_IDS --user-ids
  gsteer_add_opt INSTANCE_IDS --instance-ids
  gsteer_add_opt INSTANCE_ID --instance-id
  if [[ "${REFRESH_INPUT:-1}" != "0" ]]; then
    EXTRA_ARGS+=(--refresh-input-from-renderings)
  fi
  if [[ "${BATCH:-1}" == "0" ]]; then
    EXTRA_ARGS+=(--no-batch)
  else
    EXTRA_ARGS+=(
      --batch
      --batch-completion-window "${BATCH_COMPLETION_WINDOW:-24h}"
      --batch-poll-interval "${BATCH_POLL_INTERVAL:-60}"
      --batch-chunk-size "${MEMORY_BATCH_CHUNK_SIZE:-50}"
    )
    gsteer_add_opt BATCH_JOB_DIR --batch-job-dir
  fi
  python -u "${GSTEER_ROOT}/codes/build_offline_user_memory_by_instance.py" \
    --input-file "${MEMORY_INPUT_FILE:-${RENDERING_DIR}/user_canonical_values_with_metadata.jsonl}" \
    --rendering-file "${RENDERING_FILE}" \
    --prompt "${MEMORY_PROMPT:-${GSTEER_ROOT}/prompts/3-4_offline_user_memory.jinja2}" \
    --output-dir "${RENDERING_DIR}" \
    --output-file "${MEMORY_OUTPUT_FILE:-${RENDERING_DIR}/offline_user_memory_by_instance_gpt54.jsonl}" \
    --model "${GPT_MODEL:-gpt-5.4}" \
    --sample-k "${SAMPLE_K:--1}" \
    --max-output-tokens "${MEMORY_MAX_OUTPUT_TOKENS:-512}" \
    --temperature "${MEMORY_TEMPERATURE:-0.7}" \
    --top-p "${MEMORY_TOP_P:-1.0}" \
    --max-retries "${MEMORY_MAX_RETRIES:-10}" \
    "${EXTRA_ARGS[@]}"
}

run_rollouts() {
  EXTRA_ARGS=()
  gsteer_add_opt INSTANCE_IDS --instance-ids
  gsteer_add_opt MAX_RECORDS --max-records
  gsteer_add_opt SAMPLE_K --sample-k
  gsteer_add_flag SHUFFLE --shuffle
  gsteer_add_flag DRY_RUN --dry-run
  gsteer_add_flag OVERWRITE --overwrite
  if [[ -n "${PATH_IDS:-}" ]]; then
    for path_id in ${PATH_IDS//,/ }; do
      [[ -n "${path_id}" ]] && EXTRA_ARGS+=(--path-id "${path_id}")
    done
  fi
  if [[ -n "${SCENARIO_IDS:-}" ]]; then
    for scenario_id in ${SCENARIO_IDS//,/ }; do
      [[ -n "${scenario_id}" ]] && EXTRA_ARGS+=(--scenario-id "${scenario_id}")
    done
  fi
  python -u "${GSTEER_ROOT}/codes/build_offline_sft_rollouts.py" \
    --min-instance-id "${MIN_INSTANCE_ID:-10}" \
    --trajectory-dir "${TRAJECTORY_DIR}" \
    --target-dir "${TARGET_DIR}" \
    --rendering-file "${RENDERING_FILE}" \
    --reasoning-prompt "${REASONING_PROMPT:-${GSTEER_ROOT}/prompts/3-2_offline_train_data_reasoning.jinja2}" \
    --stop-prompt "${STOP_PROMPT:-${GSTEER_ROOT}/prompts/3-3_offline_train_data_stop.jinja2}" \
    --output-dir "${ROLLOUT_DIR}" \
    --model-path "${MODEL_PATH:-Qwen/Qwen3-32B}" \
    --model-cache-dir "${MODEL_CACHE_DIR}" \
    --device-map "${DEVICE_MAP:-auto}" \
    --max-new-tokens "${ROLLOUT_MAX_NEW_TOKENS:-${MAX_NEW_TOKENS:-1024}}" \
    --temperature "${ROLLOUT_TEMPERATURE:-0.7}" \
    --top-p "${ROLLOUT_TOP_P:-1.0}" \
    --max-retries "${ROLLOUT_MAX_RETRIES:-2}" \
    "${EXTRA_ARGS[@]}"
}

run_slot_jsonl() {
  python -u "${GSTEER_ROOT}/codes/build_sft_slot_memory_jsonl.py" \
    --rollout-dir "${ROLLOUT_DIR}" \
    --trajectory-dir "${TRAJECTORY_DIR}" \
    --rendering-file "${RENDERING_FILE}" \
    --output-dir "${SLOT_MEMORY_DIR}"
}

run_slot_faiss() {
  if gsteer_bool_env DRY_RUN; then
    echo "DRY_RUN=1: skipping FAISS embedding/index construction."
    return
  fi
  python -u "${GSTEER_ROOT}/codes/build_sft_slot_memory_faiss.py" \
    --by-user-dir "${SLOT_MEMORY_DIR}/by_user" \
    --output-dir "${FAISS_DIR}" \
    --model "${FAISS_MODEL:-sentence-transformers/all-mpnet-base-v2}" \
    --model-cache-dir "${MODEL_CACHE_DIR}" \
    --batch-size "${FAISS_BATCH_SIZE:-64}" \
    --device "${FAISS_DEVICE:-cuda:0}"
}

run_sft_input() {
  EXTRA_ARGS=()
  gsteer_add_opt INSTANCE_IDS --instance-ids
  gsteer_add_opt INSTANCE_ID --instance-id
  gsteer_add_opt SAMPLE_K --sample-k
  gsteer_add_flag DRY_RUN --dry-run
  python -u "${GSTEER_ROOT}/codes/build_sft_rollout_inputs.py" \
    --rollout-dir "${ROLLOUT_DIR}" \
    --trajectory-dir "${TRAJECTORY_DIR}" \
    --target-dir "${TARGET_DIR}" \
    --memory-file "${MEMORY_OUTPUT_FILE:-${RENDERING_DIR}/offline_user_memory_by_instance_gpt54.jsonl}" \
    --faiss-dir "${FAISS_DIR}" \
    --model-cache-dir "${MODEL_CACHE_DIR}" \
    --output-dir "${SFT_INPUT_DIR:-${BALANCED_DIR}/offline_sft_input}" \
    --search-k "${SEARCH_K:-15}" \
    --top-k "${TOP_K:-3}" \
    --device "${SFT_INPUT_DEVICE:-cuda:0}" \
    "${EXTRA_ARGS[@]}"
}

case "${STEP}" in
  all) run_persona; run_render; run_memory; run_rollouts; run_slot_jsonl; run_slot_faiss; run_sft_input ;;
  persona) run_persona ;;
  render) run_render ;;
  memory) run_memory ;;
  rollouts) run_rollouts ;;
  slot-jsonl) run_slot_jsonl ;;
  slot-faiss) run_slot_faiss ;;
  slot-memory) run_slot_jsonl; run_slot_faiss ;;
  sft-input) run_sft_input ;;
esac
