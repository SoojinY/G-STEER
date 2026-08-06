#!/usr/bin/env bash
#SBATCH --gres=gpu:2
#SBATCH --output=${GSTEER_ROOT:-.}/logs/infer-online-states-%j.out
#SBATCH --error=${GSTEER_ROOT:-.}/logs/infer-online-states-%j.out

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/lib.sh"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  echo "Usage: bash scripts/infer_online_states.sh"
  exit 0
fi
if (($#)); then
  echo "Unexpected arguments: $*" >&2
  exit 2
fi

gsteer_activate_conda
gsteer_cd_root
gsteer_setup_model_cache

BASE_INFER_SCRIPT="${BASE_INFER_SCRIPT:-${GSTEER_ROOT}/scripts/infer.sh}"
FAISS_BUILD_SCRIPT="${FAISS_BUILD_SCRIPT:-${GSTEER_ROOT}/codes/build_sft_slot_memory_faiss.py}"
BALANCED_DIR="${BALANCED_DIR:-${GSTEER_ROOT}/balanced}"
RESULT_ROOT="${RESULT_ROOT:-${GSTEER_ROOT}/results/balanced/online_state}"
SPLIT="${SPLIT:-test}"
ADAPTERS="${ADAPTERS:-sft1,sft2,grpo1,grpo2}"
USER_SIM_BASE_URL="${USER_SIM_BASE_URL:-http://localhost:8001/v1}"
USER_SIM_HEALTHCHECK="${USER_SIM_HEALTHCHECK:-1}"
FAISS_BUILD_DEVICE="${FAISS_BUILD_DEVICE:-cuda:0}"

mkdir -p "${RESULT_ROOT}/epoch1" "${RESULT_ROOT}/epoch2"

detect_devices() {
  if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    local raw_devices=()
    local device
    IFS=',' read -ra raw_devices <<< "${CUDA_VISIBLE_DEVICES}"
    for device in "${raw_devices[@]}"; do
      device="${device//[[:space:]]/}"
      [[ -n "${device}" ]] && printf '%s\n' "${device}"
    done
    return
  fi
  local gpu_count="${SLURM_GPUS_ON_NODE:-1}"
  if [[ ! "${gpu_count}" =~ ^[0-9]+$ ]] || (( gpu_count < 1 )); then
    gpu_count=1
  fi
  local index
  for ((index = 0; index < gpu_count; index++)); do
    printf '%s\n' "${index}"
  done
}

adapter_key() {
  case "${1##*/}" in
    sft1|sft-1|sft_epoch1|sft-epoch1|qwen3-8b-lora-agent-sft-epoch1) printf 'sft1\n' ;;
    sft2|sft-2|sft_epoch2|sft-epoch2|qwen3-8b-lora-agent-sft-epoch2) printf 'sft2\n' ;;
    grpo1|grpo-1|grpo_epoch1|grpo-epoch1|grpo_from_sft_epoch1|qwen3-8b-lora-agent-grpo-from-sft-epoch1) printf 'grpo1\n' ;;
    grpo2|grpo-2|grpo_epoch2|grpo-epoch2|grpo_from_sft_epoch2|qwen3-8b-lora-agent-grpo-from-sft-epoch2) printf 'grpo2\n' ;;
    *) echo "Unknown adapter selector: $1" >&2; return 1 ;;
  esac
}

add_unique() {
  local value="$1"
  local existing
  for existing in "${SELECTED[@]}"; do
    [[ "${existing}" == "${value}" ]] && return
  done
  SELECTED+=("${value}")
}

adapter_path() {
  case "$1" in
    sft1) printf '%s/adapter/qwen3-8b-lora-agent-sft-epoch1\n' "${BALANCED_DIR}" ;;
    sft2) printf '%s/adapter/qwen3-8b-lora-agent-sft-epoch2\n' "${BALANCED_DIR}" ;;
    grpo1) printf '%s/adapter/qwen3-8b-lora-agent-grpo-from-sft-epoch1\n' "${BALANCED_DIR}" ;;
    grpo2) printf '%s/adapter/qwen3-8b-lora-agent-grpo-from-sft-epoch2\n' "${BALANCED_DIR}" ;;
  esac
}

state_dir() {
  case "$1" in
    sft1|grpo1) printf '%s\n' "${EPOCH1_STATE_DIR:-${BALANCED_DIR}/online_grpo_memory/grpo-sft-epoch1}" ;;
    sft2|grpo2) printf '%s\n' "${EPOCH2_STATE_DIR:-${BALANCED_DIR}/online_grpo_memory/grpo-sft-epoch2}" ;;
  esac
}

output_label() {
  case "$1" in
    sft1) printf 'gsteer_sft_epoch1\n' ;;
    sft2) printf 'gsteer_sft_epoch2\n' ;;
    grpo1) printf 'gsteer_grpo_epoch1\n' ;;
    grpo2) printf 'gsteer_grpo_epoch2\n' ;;
  esac
}

output_dir() {
  case "$1" in
    sft1|grpo1) printf '%s/epoch1\n' "${RESULT_ROOT}" ;;
    sft2|grpo2) printf '%s/epoch2\n' "${RESULT_ROOT}" ;;
  esac
}

require_file() {
  if [[ ! -f "$1" ]]; then
    echo "Missing $2: $1" >&2
    exit 1
  fi
}

require_dir() {
  if [[ ! -d "$1" ]]; then
    echo "Missing $2: $1" >&2
    exit 1
  fi
}

check_user_sim_server() {
  if gsteer_bool_env DRY_RUN || [[ "${USER_SIM_HEALTHCHECK}" != "1" ]]; then
    return
  fi
  python - "${USER_SIM_BASE_URL}" <<'PY'
import sys
import urllib.request

base_url = sys.argv[1].rstrip("/")
models_url = f"{base_url}/models"
try:
    with urllib.request.urlopen(models_url, timeout=10) as response:
        if response.status >= 400:
            raise RuntimeError(f"HTTP {response.status}")
except Exception as exc:
    raise SystemExit(
        "User simulator server is not reachable before inference:\n"
        f"  {models_url}\n"
        f"  {exc}\n"
    ) from exc
print(f"User simulator server OK: {models_url}")
PY
}

ensure_faiss() {
  local state="$1"
  local by_user_dir="${state}/memory/by_user"
  local faiss_dir="${state}/memory/faiss_by_user"
  local manifest="${faiss_dir}/faiss_manifest.json"

  require_file "${state}/profiles/online_profiles_latest.jsonl" "profile file"
  require_file "${state}/memory/online_memory.jsonl" "online memory file"
  require_dir "${by_user_dir}" "online memory by-user dir"

  if gsteer_bool_env DRY_RUN || gsteer_bool_env SKIP_FAISS_BUILD; then
    return
  fi
  if ! gsteer_bool_env FORCE_REBUILD_FAISS && [[ -f "${manifest}" ]]; then
    return
  fi

  python -u "${FAISS_BUILD_SCRIPT}" \
    --by-user-dir "${by_user_dir}" \
    --output-dir "${faiss_dir}" \
    --device "${FAISS_BUILD_DEVICE}"
}

ensure_selected_inputs() {
  local key="$1"
  local adapter
  local state
  adapter="$(adapter_path "${key}")"
  state="$(state_dir "${key}")"
  require_file "${adapter}/adapter_config.json" "adapter config"
  require_file "${state}/profiles/online_profiles_latest.jsonl" "profile file"
  if ! gsteer_bool_env DRY_RUN; then
    require_file "${state}/memory/faiss_by_user/faiss_manifest.json" "FAISS manifest"
  fi
}

mapfile -t DEVICES < <(detect_devices)
if (( ${#DEVICES[@]} < 1 )); then
  echo "No GPU devices detected." >&2
  exit 1
fi
MAX_PARALLEL="${MAX_PARALLEL:-${#DEVICES[@]}}"
if [[ ! "${MAX_PARALLEL}" =~ ^[0-9]+$ ]] || (( MAX_PARALLEL < 1 || MAX_PARALLEL > ${#DEVICES[@]} )); then
  echo "MAX_PARALLEL must be between 1 and ${#DEVICES[@]}." >&2
  exit 1
fi

SELECTED=()
for raw_adapter in ${ADAPTERS//,/ }; do
  key="$(adapter_key "${raw_adapter}")"
  add_unique "${key}"
done

SELECTED_STATES=()
for key in "${SELECTED[@]}"; do
  state="$(state_dir "${key}")"
  found=0
  for existing in "${SELECTED_STATES[@]}"; do
    [[ "${existing}" == "${state}" ]] && found=1 && break
  done
  (( found == 0 )) && SELECTED_STATES+=("${state}")
done

check_user_sim_server
for state in "${SELECTED_STATES[@]}"; do
  ensure_faiss "${state}"
done
for key in "${SELECTED[@]}"; do
  ensure_selected_inputs "${key}"
done

pids=()
pid_labels=()

wait_batch() {
  local failed=0
  local index
  for index in "${!pids[@]}"; do
    if wait "${pids[$index]}"; then
      echo "Finished ${pid_labels[$index]}"
    else
      echo "Failed ${pid_labels[$index]}" >&2
      failed=1
    fi
  done
  pids=()
  pid_labels=()
  return "${failed}"
}

launch_one() {
  local key="$1"
  local device="$2"
  local adapter
  local state
  local label
  local result_dir
  local log_file

  adapter="$(adapter_path "${key}")"
  state="$(state_dir "${key}")"
  label="$(output_label "${key}")"
  result_dir="$(output_dir "${key}")"
  mkdir -p "${result_dir}"
  log_file="${GSTEER_ROOT}/logs/infer-${label}-${SLURM_JOB_ID:-local}.out"

  (
    CUDA_VISIBLE_DEVICES="${device}" \
    BALANCED_DIR="${BALANCED_DIR}" \
    SPLIT="${SPLIT}" \
    AGENT_ADAPTER="${adapter}" \
    AGENT_GPUS=1 \
    NUM_GPUS=1 \
    OUTPUT_JSONL="${result_dir}/${label}.jsonl" \
    PROFILE_FILE="${state}/profiles/online_profiles_latest.jsonl" \
    FAISS_DIR="${state}/memory/faiss_by_user" \
    FAISS_DEVICE="${FAISS_DEVICE:-cuda:0}" \
    USER_SIM_BASE_URL="${USER_SIM_BASE_URL}" \
    USER_SIM_MODEL="${USER_SIM_MODEL:-Qwen/Qwen3-32B}" \
    OVERWRITE="${OVERWRITE:-1}" \
    bash "${BASE_INFER_SCRIPT}"
  ) > "${log_file}" 2>&1 &

  pids+=("$!")
  pid_labels+=("${key} on GPU ${device}; log=${log_file}")
}

echo "Selected adapters: ${SELECTED[*]}"
echo "Devices: ${DEVICES[*]}"
echo "MAX_PARALLEL=${MAX_PARALLEL}"
echo "RESULT_ROOT=${RESULT_ROOT}"

failed=0
for index in "${!SELECTED[@]}"; do
  device="${DEVICES[$((index % MAX_PARALLEL))]}"
  launch_one "${SELECTED[$index]}" "${device}"
  if (( ${#pids[@]} >= MAX_PARALLEL )); then
    wait_batch || failed=1
  fi
done
if (( ${#pids[@]} > 0 )); then
  wait_batch || failed=1
fi
exit "${failed}"
