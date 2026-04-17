#!/usr/bin/env bash
#SBATCH --output=/lustre/soojiny/logs/elicitation-target-revalidation-alleviate-qwen-%j.out
#SBATCH --error=/lustre/soojiny/logs/elicitation-target-revalidation-alleviate-qwen-%j.out

set -euo pipefail
set -x

source /home/soojiny/s/etc/profile.d/conda.sh
conda activate iprag310
echo "--- after conda ---"

cd /lustre/soojiny/User-DR
pwd

python /lustre/soojiny/User-DR/codes/elicitation_target_revalidation_alleviate.py \
  --backend qwen \
  --input-dir "${INPUT_DIR:-/lustre/soojiny/User-DR/data/elicitation_target_valid_gpt}" \
  --prompt "${PROMPT:-/lustre/soojiny/User-DR/prompts/1_elicitation_target_validation_alleviate.jinja2}" \
  --output-dir "${OUTPUT_DIR:-/lustre/soojiny/User-DR/data/elicitation_target_valid_gpt_alleviate}" \
  --model-path "${MODEL_PATH:-Qwen/Qwen2.5-32B-Instruct}" \
  --sample-k "${SAMPLE_K:--1}" \
  --max-new-tokens "${MAX_NEW_TOKENS:-4096}" \
  "$@"
