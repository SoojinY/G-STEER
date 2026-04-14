#!/usr/bin/env bash
#SBATCH --output=/lustre/soojiny/logs/elicitation-target-%j.out
#SBATCH --error=/lustre/soojiny/logs/elicitation-target-%j.out

set -euo pipefail
set -x

source /home/soojiny/s/etc/profile.d/conda.sh
conda activate iprag310
echo "--- after conda ---"

cd /lustre/soojiny/User-DR
pwd

python /lustre/soojiny/User-DR/codes/elicitation_target_generation.py \
  --input /lustre/soojiny/User-DR/data/criteria150.jsonl \
  --prompt /lustre/soojiny/User-DR/prompts/0_elicitation_target_construction_short.jinja2 \
  --output-dir /lustre/soojiny/User-DR/data/elicitation_target \
  --model-path Qwen/Qwen2.5-32B-Instruct \
  --sample-k "${SAMPLE_K:-5}" \
  --max-new-tokens "${MAX_NEW_TOKENS:-4096}" \
  "$@"
