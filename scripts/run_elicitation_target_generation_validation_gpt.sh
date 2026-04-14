#!/usr/bin/env bash
#SBATCH --output=/lustre/soojiny/logs/elicitation-target-generation-validation-gpt-%j.out
#SBATCH --error=/lustre/soojiny/logs/elicitation-target-generation-validation-gpt-%j.out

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

python /lustre/soojiny/User-DR/codes/elicitation_target_generation_validation_gpt.py \
  --input /lustre/soojiny/User-DR/data/criteria150.jsonl \
  --generation-prompt /lustre/soojiny/User-DR/prompts/0_elicitation_target_construction.jinja2 \
  --validation-prompt /lustre/soojiny/User-DR/prompts/1_elicitation_target_validation.jinja2 \
  --output-dir /lustre/soojiny/User-DR/data/elicitation_target_valid_gpt \
  --model "${MODEL:-gpt-5.4}" \
  --sample-k "${SAMPLE_K:--1}" \
  --max-output-tokens "${MAX_OUTPUT_TOKENS:-8192}" \
  --generation-temperature "${GENERATION_TEMPERATURE:-0.7}" \
  --validation-temperature "${VALIDATION_TEMPERATURE:-0}" \
  --overwrite \
  "$@"
