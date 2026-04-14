#!/usr/bin/env bash
#SBATCH --output=/lustre/soojiny/logs/elicitation-target-validation-%j.out
#SBATCH --error=/lustre/soojiny/logs/elicitation-target-validation-%j.out

set -euo pipefail
set -x

source /home/soojiny/s/etc/profile.d/conda.sh
conda activate iprag310
echo "--- after conda ---"

cd /lustre/soojiny/User-DR
pwd

python /lustre/soojiny/User-DR/codes/elicitation_target_validation.py \
  --input-dir /lustre/soojiny/User-DR/data/elicitation_target \
  --prompt /lustre/soojiny/User-DR/prompts/1_elicitation_target_validation.jinja2 \
  --output-dir /lustre/soojiny/User-DR/data/elicitation_target_valid \
  --model-path Qwen/Qwen2.5-32B-Instruct \
  --sample-k "${SAMPLE_K:--1}" \
  --max-new-tokens "${MAX_NEW_TOKENS:-4096}" \
  "$@"
