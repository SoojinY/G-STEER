#!/usr/bin/env bash
#SBATCH --output=/lustre/soojiny/logs/elicitation-target-revalidation-v2-gpt-%j.out
#SBATCH --error=/lustre/soojiny/logs/elicitation-target-revalidation-v2-gpt-%j.out

set -euo pipefail
set -x

source /home/soojiny/s/etc/profile.d/conda.sh
conda activate iprag310
echo "--- after conda ---"

cd /lustre/soojiny/User-DR
pwd

set +x
if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  echo "ERROR: OPENAI_API_KEY is not set. Run: export OPENAI_API_KEY='...'"
  exit 1
fi
set -x

python /lustre/soojiny/User-DR/codes/elicitation_target_revalidation_v2.py \
  --backend gpt \
  --input-dir "${INPUT_DIR:-/lustre/soojiny/User-DR/data/elicitation_target_valid_gpt}" \
  --prompt "${PROMPT:-/lustre/soojiny/User-DR/prompts/1_elicitation_target_validation_v2.jinja2}" \
  --output-dir "${OUTPUT_DIR:-/lustre/soojiny/User-DR/data/elicitation_target_valid_gpt_v2}" \
  --model "${MODEL:-gpt-5.4}" \
  --sample-k "${SAMPLE_K:--1}" \
  --max-output-tokens "${MAX_OUTPUT_TOKENS:-8192}" \
  --temperature "${TEMPERATURE:-0.0}" \
  --batch-chunk-size "${BATCH_CHUNK_SIZE:-25}" \
  "$@"
