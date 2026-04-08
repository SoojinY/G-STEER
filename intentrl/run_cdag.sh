#!/usr/bin/env bash
#SBATCH --output=/lustre/soojiny/logs/cdag-%j.out
#SBATCH --error=/lustre/soojiny/logs/cdag-%j.out

set -euo pipefail
set -x

source /home/soojiny/s/etc/profile.d/conda.sh
conda activate iprag310
echo "--- after conda ---"
cd /lustre/soojiny/intentrl
pwd

python build_cdag_for_pdrbench.py \
  --intentrl-prompts /lustre/soojiny/intentrl/prompts/pdr_cdag.jinja2 \
  --queries /lustre/soojiny/pdr-bench/data/prompt_data/queries150_en.jsonl \
  --criteria /lustre/soojiny/pdr-bench/data/criteria_data/criteria150_en.jsonl \
  --output-dir ./cdag_outputs \
  --model-path Qwen/Qwen2.5-32B-Instruct \
  --max-samples 5
