#!/bin/bash

# 로그 파일 설정 (자고 일어나서 확인용)
LOG_FILE="annotation_deepseek_promptv2.log"

echo "=== [$(date)] 실험 1 시작 ===" | tee -a $LOG_FILE


# 1. DeepSeek-R1 실험 실행
echo ">>> 1-1. Running DeepSeek-R1 validation split..." | tee -a $LOG_FILE
python data_classification_deepseekr1_2.py >> $LOG_FILE 2>&1

# 프로세스 종료 후 VRAM이 완전히 비워질 시간을 줌
sleep 30
pkill -u $USER -9 python
sleep 10


echo ">>> 1-2. Running DeepSeek-R1 train split..." | tee -a $LOG_FILE
python data_classification_deepseekr1.py >> $LOG_FILE 2>&1


echo "=== [$(date)] 모든 실험 1 종료! 고생했어! ===" | tee -a $LOG_FILE