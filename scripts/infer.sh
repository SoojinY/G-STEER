#!/usr/bin/env bash
#SBATCH --gres=gpu:4
#SBATCH --output=${GSTEER_ROOT:-.}/logs/infer-%j.out
#SBATCH --error=${GSTEER_ROOT:-.}/logs/infer-%j.out

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/lib.sh"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  echo "Usage: bash scripts/infer.sh"
  exit 0
fi
if (($#)); then
  echo "Unexpected arguments: $*" >&2
  exit 2
fi

gsteer_activate_conda
gsteer_cd_root
gsteer_setup_model_cache

BALANCED_DIR="${BALANCED_DIR:-${GSTEER_ROOT}/balanced}"
RESULT_DIR="${RESULT_DIR:-${GSTEER_ROOT}/results/balanced/online_state}"
OUTPUT_JSONL="${OUTPUT_JSONL:-${RESULT_DIR}/gsteer_inference.jsonl}"
SPLIT="${SPLIT:-test}"
TEST_SPLIT="${TEST_SPLIT:-${GSTEER_ROOT}/splits/test_split_id_balanced.csv}"
AGENT_ADAPTER="${AGENT_ADAPTER:-${GSTEER_ROOT}/models/gsteer-qwen3-8b-lora-slot-sft-grpo}"
USER_SIM_BASE_URL="${USER_SIM_BASE_URL:-http://localhost:8001/v1}"
DEFAULT_AGENT_MODEL="$(gsteer_qwen32b_model_default)"
NUM_GPUS="$(gsteer_infer_num_gpus)"
AGENT_GPUS="${AGENT_GPUS:-${NUM_GPUS}}"

EXTRA_ARGS=()
gsteer_add_opt INSTANCE_IDS --instance-ids
gsteer_add_opt INSTANCE_ID --instance-id
gsteer_add_opt SPLIT --split
gsteer_add_opt TEST_SPLIT --test-split
gsteer_add_opt SAMPLE_K --sample-k
gsteer_add_opt USER_SIM_BASE_URL --user-sim-base-url
gsteer_add_opt AGENT_ADAPTER --agent-adapter
gsteer_add_opt PROFILE_SEED --profile-seed
gsteer_add_flag DRY_RUN --dry-run
gsteer_add_flag MOCK_BACKENDS --mock-backends
gsteer_add_flag OVERWRITE --overwrite
gsteer_add_flag APPEND --append
gsteer_add_flag INCLUDE_SAME_INSTANCE_MEMORY --include-same-instance-memory

python -u "${GSTEER_ROOT}/codes/inference.py" \
  --output-jsonl "${OUTPUT_JSONL}" \
  --target-dir "${TARGET_DIR:-${GSTEER_ROOT}/data/elicitation_targets_valid}" \
  --persona-file "${PERSONA_FILE:-${GSTEER_ROOT}/data/user_persona_per_instance.jsonl}" \
  --profile-file "${PROFILE_FILE:-${GSTEER_ROOT}/data/offline_target_renderings/offline_user_memory_by_instance_gpt54.jsonl}" \
  --agent-prompt "${AGENT_PROMPT:-${GSTEER_ROOT}/prompts/4_agent.jinja2}" \
  --user-sim-prompt "${USER_SIM_PROMPT:-${GSTEER_ROOT}/prompts/5-2_user_simulator.jinja2}" \
  --agent-model "${AGENT_MODEL:-${DEFAULT_AGENT_MODEL}}" \
  --agent-gpus "${AGENT_GPUS}" \
  --agent-device-map "${AGENT_DEVICE_MAP:-auto}" \
  --agent-max-new-tokens "${AGENT_MAX_NEW_TOKENS:-1024}" \
  --agent-temperature "${AGENT_TEMPERATURE:-0.7}" \
  --agent-top-p "${AGENT_TOP_P:-1.0}" \
  --user-sim-model "${USER_SIM_MODEL:-Qwen/Qwen3-32B}" \
  --user-sim-api-key "${USER_SIM_API_KEY:-EMPTY}" \
  --user-sim-timeout "${USER_SIM_TIMEOUT:-300}" \
  --user-sim-max-tokens "${USER_SIM_MAX_TOKENS:-768}" \
  --user-sim-temperature "${USER_SIM_TEMPERATURE:-0.7}" \
  --user-sim-top-p "${USER_SIM_TOP_P:-1.0}" \
  --faiss-dir "${FAISS_DIR:-${BALANCED_DIR}/offline_sft_slot_memory/faiss_by_user}" \
  --faiss-model-cache-dir "${FAISS_MODEL_CACHE_DIR:-${GSTEER_ROOT}/models}" \
  --faiss-device "${FAISS_DEVICE:-cuda:0}" \
  --faiss-top-k "${FAISS_TOP_K:-3}" \
  --faiss-search-k "${FAISS_SEARCH_K:-15}" \
  --max-step-index "${MAX_STEP_INDEX:-30}" \
  --max-agent-retries "${MAX_AGENT_RETRIES:-5}" \
  "${EXTRA_ARGS[@]}"
