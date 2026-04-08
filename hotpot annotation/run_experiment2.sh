#!/bin/bash

# 로그 파일 설정 (자고 일어나서 확인용)
LOG_FILE="experiment_log2.log"

echo "=== [$(date)] 실험 2 시작 ===" | tee -a $LOG_FILE


# echo ">>> 2-1. Running Qwen3 validation split..." | tee -a $LOG_FILE
# python data_classification_qwen3_2.py >> $LOG_FILE 2>&1

# # 프로세스 종료 후 VRAM이 완전히 비워질 시간을 줌
# sleep 30
# pkill -u $USER -9 python
# sleep 10

echo ">>> 2-2. Running Qwen3 train split..." | tee -a $LOG_FILE
python data_classification_qwen3.py >> $LOG_FILE 2>&1

# 프로세스 종료 후 VRAM이 완전히 비워질 시간을 줌
sleep 30
pkill -u $USER -9 python
sleep 10


echo "=== [$(date)] 모든 실험 2 종료! 고생했어! ===" | tee -a $LOG_FILE