#!/usr/bin/env bash
set -euo pipefail

GSTEER_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GSTEER_ROOT="${GSTEER_ROOT:-$(cd "${GSTEER_SCRIPT_DIR}/.." && pwd)}"
export GSTEER_ROOT
export PYTHONPATH="${GSTEER_ROOT}/codes:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE="${PYTHONDONTWRITEBYTECODE:-1}"

gsteer_bool_env() {
  case "${!1:-0}" in
    1|true|TRUE|yes|YES|on|ON) return 0 ;;
    *) return 1 ;;
  esac
}

gsteer_activate_conda() {
  if gsteer_bool_env SKIP_CONDA; then
    return
  fi
  if [[ -n "${CONDA_SH:-}" && -f "${CONDA_SH}" ]]; then
    source "${CONDA_SH}"
  fi
  if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)" >/dev/null 2>&1 || true
    conda activate "${CONDA_ENV:-gsteer}" >/dev/null 2>&1 || true
  fi
}

gsteer_cd_root() {
  cd "${GSTEER_ROOT}"
  mkdir -p logs
}

gsteer_run_tag() {
  if [[ -n "${RUN_TAG:-}" ]]; then
    printf '%s\n' "${RUN_TAG}"
  else
    date -u +"%Y%m%dT%H%M%SZ"
  fi
}

gsteer_require_openai_key() {
  local args=" $* "
  if gsteer_bool_env DRY_RUN || [[ "${args}" == *" --dry-run "* ]]; then
    return
  fi
  if [[ -z "${OPENAI_API_KEY:-}" ]]; then
    echo "ERROR: OPENAI_API_KEY is not set." >&2
    exit 1
  fi
}

gsteer_setup_model_cache() {
  MODEL_CACHE_DIR="${MODEL_CACHE_DIR:-${GSTEER_ROOT}/models}"
  mkdir -p "${MODEL_CACHE_DIR}"
  export MODEL_CACHE_DIR
  export HF_HOME="${HF_HOME:-${MODEL_CACHE_DIR}}"
  export HF_HUB_CACHE="${HF_HUB_CACHE:-${MODEL_CACHE_DIR}/hub}"
  export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${MODEL_CACHE_DIR}}"
  export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
}

gsteer_add_opt() {
  local env_name="$1"
  local option="$2"
  local value="${!env_name:-}"
  if [[ -n "${value}" ]]; then
    EXTRA_ARGS+=("${option}" "${value}")
  fi
}

gsteer_add_flag() {
  local env_name="$1"
  local option="$2"
  if gsteer_bool_env "${env_name}"; then
    EXTRA_ARGS+=("${option}")
  fi
}

gsteer_infer_num_gpus() {
  if [[ -n "${NUM_GPUS:-}" ]]; then
    printf '%s\n' "${NUM_GPUS}"
  elif [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    python - <<'PY'
import os
visible = [x for x in os.environ["CUDA_VISIBLE_DEVICES"].split(",") if x.strip()]
print(len(visible) or 1)
PY
  else
    python - <<'PY'
try:
    import torch
    print(torch.cuda.device_count() or 1)
except Exception:
    print(1)
PY
  fi
}

gsteer_qwen32b_model_default() {
  local model_root="${GSTEER_ROOT}/models/models--Qwen--Qwen3-32B"
  local revision=""
  if [[ -f "${model_root}/refs/main" ]]; then
    revision="$(cat "${model_root}/refs/main")"
  fi
  local snapshot="${model_root}/snapshots/${revision}"
  if [[ -n "${revision}" && -d "${snapshot}" ]]; then
    printf '%s\n' "${snapshot}"
  else
    printf '%s\n' "Qwen/Qwen3-32B"
  fi
}
