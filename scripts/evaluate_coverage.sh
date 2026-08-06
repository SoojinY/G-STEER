#!/usr/bin/env bash
#SBATCH --output=${GSTEER_ROOT:-.}/logs/evaluate-coverage-%j.out
#SBATCH --error=${GSTEER_ROOT:-.}/logs/evaluate-coverage-%j.out

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/lib.sh"

usage() {
  echo "Usage: bash scripts/evaluate_coverage.sh [cached|extract-needs|embed|all]"
}

STEP="${1:-${STEP:-cached}}"
case "${STEP}" in
  -h|--help) usage; exit 0 ;;
  cached|extract-needs|embed|all) shift || true ;;
  *) usage >&2; exit 2 ;;
esac
if (($#)); then
  echo "Unexpected arguments: $*" >&2
  usage >&2
  exit 2
fi

gsteer_activate_conda
gsteer_cd_root

run_cached() {
  python "${GSTEER_ROOT}/scripts/evaluate_cached_coverage.py" \
    --primary-threshold "${PRIMARY_THRESHOLD:-0.55}"
}

run_extract_needs() {
  gsteer_require_openai_key
  INPUT_ARGS=()
  if [[ -n "${INPUT_JSONL:-}" ]]; then
    INPUT_ARGS+=(--input "${INPUT_JSONL}")
  elif [[ -n "${INPUT_JSONLS:-}" ]]; then
    for input_path in ${INPUT_JSONLS//,/ }; do
      [[ -n "${input_path}" ]] && INPUT_ARGS+=(--input "${input_path}")
    done
  else
    INPUT_ARGS+=(
      --input "${RESULT_ROOT:-${GSTEER_ROOT}/results/balanced/online_state}/epoch1/gsteer_grpo_epoch1.jsonl"
      --input "${RESULT_ROOT:-${GSTEER_ROOT}/results/balanced/online_state}/epoch1/gsteer_sft_epoch1.jsonl"
      --input "${RESULT_ROOT:-${GSTEER_ROOT}/results/balanced/online_state}/epoch2/gsteer_grpo_epoch2.jsonl"
      --input "${RESULT_ROOT:-${GSTEER_ROOT}/results/balanced/online_state}/epoch2/gsteer_sft_epoch2.jsonl"
    )
  fi
  EXTRA_ARGS=()
  gsteer_add_flag OVERWRITE --overwrite
  gsteer_add_flag DRY_RUN --dry-run
  gsteer_add_flag WRITE_DRY_RUN_REQUESTS --write-dry-run-requests
  if [[ "${BATCH:-1}" == "0" ]]; then
    EXTRA_ARGS+=(--no-batch)
  else
    EXTRA_ARGS+=(
      --batch
      --batch-completion-window "${BATCH_COMPLETION_WINDOW:-24h}"
      --batch-poll-interval "${BATCH_POLL_INTERVAL:-60}"
      --batch-chunk-size "${NEED_BATCH_CHUNK_SIZE:-200}"
    )
    gsteer_add_opt BATCH_JOB_DIR --batch-job-dir
  fi
  python -u "${GSTEER_ROOT}/codes/extract_user_needs_from_online_stop_gpt.py" \
    "${INPUT_ARGS[@]}" \
    --prompt "${NEED_PROMPT:-${GSTEER_ROOT}/prompts/7_user_need_elicit.jinja2}" \
    --output-dir "${NEED_OUTPUT_DIR:-${GSTEER_ROOT}/results/balanced/online_state/user_need_elicit_gpt54}" \
    --model "${GPT_MODEL:-gpt-5.4}" \
    --max-output-tokens "${NEED_MAX_OUTPUT_TOKENS:-1024}" \
    --temperature "${NEED_TEMPERATURE:-0}" \
    --top-p "${NEED_TOP_P:-1.0}" \
    --max-retries "${NEED_MAX_RETRIES:-2}" \
    "${EXTRA_ARGS[@]}"
}

run_embed() {
  gsteer_setup_model_cache
  python -u "${GSTEER_ROOT}/codes/evaluate_elicitation_target_coverage.py" \
    --needs-dir "${NEEDS_DIR:-${GSTEER_ROOT}/results/balanced/online_state/user_need_elicit_gpt54}" \
    --targets-dir "${TARGETS_DIR:-${GSTEER_ROOT}/data/elicitation_targets_valid}" \
    --model-path "${COVERAGE_MODEL:-sentence-transformers/all-mpnet-base-v2}" \
    --output-dir "${COVERAGE_OUTPUT_DIR:-${GSTEER_ROOT}/results/balanced/coverage_eval}" \
    --primary-threshold "${PRIMARY_THRESHOLD:-0.55}" \
    --device "${COVERAGE_DEVICE:-cuda:0}" \
    --split-csv "${TEST_SPLIT:-${GSTEER_ROOT}/splits/test_split_id_balanced.csv}"
}

case "${STEP}" in
  cached) run_cached ;;
  extract-needs) run_extract_needs ;;
  embed) run_embed ;;
  all) run_extract_needs; run_embed ;;
esac
