#!/bin/bash

# 로그 파일 설정
LOG_VAL="annotation_qwen_val_v2.log"
LOG_TRAIN="annotation_qwen_train_v2.log"

echo "=== [$(date)] 실험 3 시작 ===" | tee -a $LOG_FILE


echo ">>> 3-1. [GPU 0] Running Qwen3 validation split...(v2)" | tee -a $LOG_FILE
CUDA_VISIBLE_DEVICES=0 python data_classification_qwen3_2_v2.py > $LOG_VAL 2>&1 &

echo ">>> 3-2. [GPU 1,2] Running Qwen3 train split...(v2)" | tee -a $LOG_FILE
CUDA_VISIBLE_DEVICES=1,2 python data_classification_qwen3_v2.py > $LOG_TRAIN 2>&1 &

# 위 작업들이 백그라운드(&)에서 돌아가므로, 모두 끝날 때까지 기다림
wait
echo "=== [$(date)] 모든 실험 3 종료 ===" | tee -a $LOG_FILE