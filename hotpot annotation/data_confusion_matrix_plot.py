import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
from sklearn.metrics import confusion_matrix

FILE_DEEPSEEK = "annotation_results_deepseek.jsonl"
FILE_QWEN = "annotation_results_qwen.jsonl"
OUTPUT_IMAGE = "persona_confusion_matrix.png"

def load_jsonl(file_path):
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line))
    return pd.DataFrame(data)

print("Loading and merging data...")
df_ds = load_jsonl(FILE_DEEPSEEK)
df_qw = load_jsonl(FILE_QWEN)
df_merged = pd.merge(df_ds, df_qw, on='id', suffixes=('_ds', '_qw'))

# P1~P8 순서 고정 (Unknown 제외)
labels = [f"P{i}" for i in range(1, 9)]

# 혼동 행렬 생성
cm = confusion_matrix(df_merged['persona_ds'], df_merged['persona_qw'], labels=labels)

# 시각화
plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)

plt.title('Persona Classification Confusion Matrix\n(y: DeepSeek, x: Qwen)', fontsize=15, pad=20)
plt.xlabel('Qwen Predictions', fontsize=12)
plt.ylabel('DeepSeek Predictions', fontsize=12)

plt.tight_layout()
plt.savefig(OUTPUT_IMAGE, dpi=300)
print(f"Confusion Matrix saved as '{OUTPUT_IMAGE}'")