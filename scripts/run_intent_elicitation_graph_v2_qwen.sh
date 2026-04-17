#!/usr/bin/env bash
#SBATCH --output=/lustre/soojiny/logs/intent-elicitation-graph-v2-qwen-%j.out
#SBATCH --error=/lustre/soojiny/logs/intent-elicitation-graph-v2-qwen-%j.out

set -euo pipefail
set -x

source /home/soojiny/s/etc/profile.d/conda.sh
conda activate iprag310
echo "--- after conda ---"

cd /lustre/soojiny/User-DR
pwd

python -u /lustre/soojiny/User-DR/codes/build_intent_elicitation_graph_v2.py \
  --backend qwen \
  --input-dir "${INPUT_DIR:-/lustre/soojiny/User-DR/data/elicitation_target_valid_gpt_v2}" \
  --prompt "${PROMPT:-/lustre/soojiny/User-DR/prompts/2_intent_elicitation_graph_construction_v2.jinja2}" \
  --output-dir "${OUTPUT_DIR:-/lustre/soojiny/User-DR/data/intent_elicitation_graph_v2}" \
  --model-path "${MODEL_PATH:-Qwen/Qwen2.5-32B-Instruct}" \
  --sample-k "${SAMPLE_K:--1}" \
  --max-new-tokens "${MAX_NEW_TOKENS:-4096}" \
  --temperature "${TEMPERATURE:-0.3}" \
  --top-p "${TOP_P:-1.0}" \
  --max-retries "${MAX_RETRIES:-10}" \
  "$@"
