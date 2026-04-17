#!/usr/bin/env bash
#SBATCH --output=/lustre/soojiny/logs/elicitation-target-revalidation-v2-qwen-%j.out
#SBATCH --error=/lustre/soojiny/logs/elicitation-target-revalidation-v2-qwen-%j.out

set -euo pipefail
set -x

source /home/soojiny/s/etc/profile.d/conda.sh
conda activate iprag310
echo "--- after conda ---"

cd /lustre/soojiny/User-DR
pwd

python /lustre/soojiny/User-DR/codes/elicitation_target_revalidation_v2.py \
  --backend qwen \
  --input-dir "${INPUT_DIR:-/lustre/soojiny/User-DR/data/elicitation_target_valid_gpt}" \
  --prompt "${PROMPT:-/lustre/soojiny/User-DR/prompts/1_elicitation_target_validation_v2.jinja2}" \
  --output-dir "${OUTPUT_DIR:-/lustre/soojiny/User-DR/data/elicitation_target_valid_gpt_v2_qwen}" \
  --model-path "${MODEL_PATH:-Qwen/Qwen2.5-32B-Instruct}" \
  --sample-k "${SAMPLE_K:-50}" \
  --max-new-tokens "${MAX_NEW_TOKENS:-8192}" \
  --temperature "${TEMPERATURE:-0.0}" \
  --top-p "${TOP_P:-1.0}" \
  "$@"
