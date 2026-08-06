#!/usr/bin/env bash
#SBATCH --output=${GSTEER_ROOT:-.}/logs/prepare-targets-%j.out
#SBATCH --error=${GSTEER_ROOT:-.}/logs/prepare-targets-%j.out

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/lib.sh"

usage() {
  echo "Usage: bash scripts/prepare_targets.sh [all|revalidate|graph|trajectory]"
}

STEP="${1:-${STEP:-all}}"
case "${STEP}" in
  -h|--help) usage; exit 0 ;;
  all|revalidate|graph|trajectory) shift || true ;;
  *) usage >&2; exit 2 ;;
esac
if (($#)); then
  echo "Unexpected arguments: $*" >&2
  usage >&2
  exit 2
fi

gsteer_activate_conda
gsteer_cd_root

run_revalidate() {
  gsteer_require_openai_key
  python -u "${GSTEER_ROOT}/codes/elicitation_target_revalidation.py" \
    --input-dir "${TARGET_INITIAL_DIR:-${GSTEER_ROOT}/data/elicitation_targets_initial}" \
    --prompt "${TARGET_VALIDATION_PROMPT:-${GSTEER_ROOT}/prompts/1_elicitation_target_validation.jinja2}" \
    --output-dir "${TARGET_VALID_DIR:-${GSTEER_ROOT}/data/elicitation_targets_valid}" \
    --model "${GPT_MODEL:-gpt-5.4}" \
    --sample-k "${SAMPLE_K:--1}" \
    --max-output-tokens "${TARGET_VALIDATION_MAX_OUTPUT_TOKENS:-8192}" \
    --temperature "${TARGET_VALIDATION_TEMPERATURE:-0.0}" \
    --batch-chunk-size "${TARGET_VALIDATION_BATCH_CHUNK_SIZE:-25}"
}

run_graph() {
  gsteer_require_openai_key
  python -u "${GSTEER_ROOT}/codes/build_intent_elicitation_graph.py" \
    --input-dir "${TARGET_VALID_DIR:-${GSTEER_ROOT}/data/elicitation_targets_valid}" \
    --prompt "${GRAPH_PROMPT:-${GSTEER_ROOT}/prompts/2_intent_elicitation_graph_construction.jinja2}" \
    --output-dir "${GRAPH_DIR:-${GSTEER_ROOT}/data/intent_elicitation_graphs}" \
    --model "${GPT_MODEL:-gpt-5.4}" \
    --sample-k "${SAMPLE_K:--1}" \
    --max-output-tokens "${GRAPH_MAX_OUTPUT_TOKENS:-4096}" \
    --temperature "${GRAPH_TEMPERATURE:-0.3}" \
    --top-p "${GRAPH_TOP_P:-1.0}" \
    --max-retries "${GRAPH_MAX_RETRIES:-10}" \
    --batch \
    --batch-chunk-size "${GRAPH_BATCH_CHUNK_SIZE:-50}"
}

run_trajectory() {
  python -u "${GSTEER_ROOT}/codes/build_intent_elicitation_trajectory.py" \
    --input-dir "${GRAPH_DIR:-${GSTEER_ROOT}/data/intent_elicitation_graphs}" \
    --output-dir "${TRAJECTORY_DIR:-${GSTEER_ROOT}/data/intent_elicitation_trajectories}" \
    --sample-k "${SAMPLE_K:--1}" \
    --seed "${SEED:-42}" \
    --graph-size-cap "${GRAPH_SIZE_CAP:-10}" \
    --max-paths-per-ratio "${MAX_PATHS_PER_RATIO:-5}" \
    --partial-subgraph-samples "${PARTIAL_SUBGRAPH_SAMPLES:-8}" \
    --scenarios-per-config "${SCENARIOS_PER_CONFIG:-1}"
}

case "${STEP}" in
  all) run_revalidate; run_graph; run_trajectory ;;
  revalidate) run_revalidate ;;
  graph) run_graph ;;
  trajectory) run_trajectory ;;
esac
