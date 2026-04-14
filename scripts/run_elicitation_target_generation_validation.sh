#!/usr/bin/env bash
#SBATCH --output=/lustre/soojiny/logs/elicitation-target-generation-validation-%j.out
#SBATCH --error=/lustre/soojiny/logs/elicitation-target-generation-validation-%j.out

set -euo pipefail
set -x

source /home/soojiny/s/etc/profile.d/conda.sh
conda activate iprag310
echo "--- after conda ---"

cd /lustre/soojiny/User-DR
pwd

# INPUT: source criteria JSONL.
# GENERATION_PROMPT: prompt used to generate elicitation targets.
# VALIDATION_PROMPT: prompt used to validate generated targets.
# OUTPUT_DIR: final validated JSON outputs and run summary.
# MODEL_PATH: Hugging Face model path/name for both generation and validation.
# SAMPLE_K: number of rows to process; use -1 for all rows.
# MAX_NEW_TOKENS: token budget for each generation/validation call.
# TEMPERATURE: 0.0 means deterministic decoding.
# TOP_P: nucleus sampling value.
# Extra CLI flags such as --overwrite, --shuffle, or --seed can be appended after the script command.
python /lustre/soojiny/User-DR/codes/elicitation_target_generation_validation.py \
  --input "${INPUT:-/lustre/soojiny/User-DR/data/criteria150.jsonl}" \
  --generation-prompt "${GENERATION_PROMPT:-/lustre/soojiny/User-DR/prompts/0_elicitation_target_construction.jinja2}" \
  --validation-prompt "${VALIDATION_PROMPT:-/lustre/soojiny/User-DR/prompts/1_elicitation_target_validation.jinja2}" \
  --output-dir "${OUTPUT_DIR:-/lustre/soojiny/User-DR/data/elicitation_target_valid}" \
  --model-path "${MODEL_PATH:-Qwen/Qwen2.5-32B-Instruct}" \
  --sample-k "${SAMPLE_K:--1}" \
  --max-new-tokens "${MAX_NEW_TOKENS:-4096}" \
  --temperature "${TEMPERATURE:-0.0}" \
  --top-p "${TOP_P:-1.0}" \
  "$@"
