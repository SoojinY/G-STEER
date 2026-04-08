#!/usr/bin/env bash

source ~/.bashrc
conda activate iprag310

python /lustre/soojiny/project2/build_sepqa_semantic_candidates_sep.py \
  --answers-faiss /lustre/soojiny/project2/semantic/answers.faiss \
  --answers-meta-jsonl /lustre/soojiny/project2/semantic/answers_meta.jsonl \
  --questions-faiss /lustre/soojiny/project2/semantic/questions.faiss \
  --questions-meta-jsonl /lustre/soojiny/project2/semantic/questions_meta.jsonl \
  --split test \
  --query-jsonl  /lustre/soojiny/sepqa/SE-PQA/answer_retrieval/test/data.jsonl \
  --out-dir /lustre/soojiny/project2/semantic_candidates \
  --model-name sentence-transformers/multi-qa-mpnet-base-cos-v1 \
  --device cuda \
  --query-batch-size 128 \
  --answer-topk 20 \
  --question-topk 10 \
  --require-question-answers \
  --expand-question-path-answers \
  --per-question-answer-limit 3 \
  --resume