import pandas as pd
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import cohen_kappa_score, accuracy_score, confusion_matrix

VERSION = "v1"
# 1. 설정: 파일 경로를 실제 파일 이름으로 꼭 수정해줘!
configs = [
    {
        "split": "Train",
        "deepseek": f"annotation_result_{VERSION}/annotation_results_fullwiki_train_deepseek_{VERSION}.jsonl",
        "qwen": f"annotation_result_{VERSION}/annotation_results_fullwiki_train_qwen_{VERSION}.jsonl"
    },
    {
        "split": "Validation",
        "deepseek": f"annotation_result_{VERSION}/annotation_results_fullwiki_validation_deepseek_{VERSION}.jsonl",
        "qwen": f"annotation_result_{VERSION}/annotation_results_fullwiki_validation_qwen_{VERSION}.jsonl"
    }
]

facets = ["Entity Specificity", "Inquiry Complexity", "Knowledge Gap Type"]

def load_and_merge(ds_path, qw_path):
    def read_jsonl(p):
        data = []
        with open(p, 'r', encoding='utf-8') as f:
            for line in f:
                item = json.loads(line)
                
                # 💥 핵심 수정: 'result' 안의 데이터를 바깥으로 꺼내기 (Flattening)
                if 'result' in item and isinstance(item['result'], dict):
                    for key, value in item['result'].items():
                        item[key] = value
                        
                data.append(item)
                
        df = pd.DataFrame(data)
        # 안전장치: 컬럼명 양끝 공백 제거
        df.columns = [str(c).strip() for c in df.columns] 
        return df
    
    df_ds = read_jsonl(ds_path)
    df_qw = read_jsonl(qw_path)
    # question을 기준으로 병합 (텍스트 정규화 포함)
    df_ds['question'] = df_ds['question'].str.strip()
    df_qw['question'] = df_qw['question'].str.strip()

    print(f"DeepSeek columns: {df_ds.columns.tolist()}")
    print(f"Qwen columns: {df_qw.columns.tolist()}")
    return pd.merge(df_ds, df_qw, on='question', suffixes=('_ds', '_qw'))

# 2. 각 스플릿별 데이터 로드 및 Combined 생성
df_list = []
for config in configs:
    df_split = load_and_merge(config["deepseek"], config["qwen"])
    df_split['Split'] = config["split"] # 스플릿 구분용
    df_list.append(df_split)

# 모든 데이터를 하나로 합치기 (Combined)
df_combined = pd.concat(df_list, ignore_index=True)
df_combined['Split'] = 'Combined'

# 분석 대상 리스트 (Train, Validation + Combined)
final_dfs = df_list + [df_combined]
summary_results = []

# 3. 분석 및 시각화 루프
for df in final_dfs:
    split_name = df['Split'].iloc[0]
    print(f"Available columns in {split_name}: {df.columns.tolist()}")
    print(f"\n>>> Analyzing {split_name} (Samples: {len(df)})...")
    
    for facet in facets:
        col_ds, col_qw = f"{facet}_ds", f"{facet}_qw"

        # 💥 핵심 추가: 어떤 이상한 형태(dict, list 등)가 들어왔든 무조건 문자열로 강제 변환!
        df[col_ds] = df[col_ds].astype(str).str.strip()
        df[col_qw] = df[col_qw].astype(str).str.strip()
        
        # Unknown 제외 필터링 (데이터 정제)
        valid_df = df[(df[col_ds] != "Unknown") & (df[col_qw] != "Unknown")].copy()
        
        if len(valid_df) > 0:
            kappa = cohen_kappa_score(valid_df[col_ds], valid_df[col_qw])
            acc = accuracy_score(valid_df[col_ds], valid_df[col_qw])
            
            summary_results.append({
                "Split": split_name,
                "Facet": facet,
                "Accuracy": acc,
                "Kappa": kappa,
                "Count": len(valid_df)
            })

            # # Combined 스플릿에 대해서는 히트맵 저장
            # if split_name == "Combined":
            #     labels = sorted(list(set(valid_df[col_ds]) | set(valid_df[col_qw])))
            #     cm = confusion_matrix(valid_df[col_ds], valid_df[col_qw], labels=labels)
            #     plt.figure(figsize=(6, 5))
            #     sns.heatmap(cm, annot=True, fmt='d', cmap='magma', xticklabels=labels, yticklabels=labels)
            #     plt.title(f"Combined Agreement: {facet}\n($\kappa$={kappa:.3f})")
            #     plt.tight_layout()
            #     plt.savefig(f"agreement_combined_{facet.replace(' ', '_').lower()}.png")
            #     plt.close()

# 4. 결과 요약 및 출력
summary_df = pd.DataFrame(summary_results)

# Accuracy 피벗 테이블 (퍼센트로 변환)
pivot_acc = summary_df.pivot(index="Facet", columns="Split", values="Accuracy")
pivot_acc = pivot_acc[["Train", "Validation", "Combined"]] * 100

# Kappa 피벗 테이블
pivot_kappa = summary_df.pivot(index="Facet", columns="Split", values="Kappa")
pivot_kappa = pivot_kappa[["Train", "Validation", "Combined"]]

print("\n" + "="*70)
print(f"📊 FINAL AGREEMENT SUMMARY [{VERSION}]")
print("="*70)

print("🎯 [ 1. Percent Agreement (%) ] - 단순 일치도")
print(pivot_acc.applymap(lambda x: f"{x:.2f}%").to_string())
print("-" * 70)

print("⚖️ [ 2. Cohen's Kappa (κ) ] - 우연 보정 일치도")
print(pivot_kappa.applymap(lambda x: f"{x:.4f}").to_string())
print("="*70)
print("Tip: 일치도(%)는 높은데 Kappa가 낮다면, 특정 클래스로의 쏠림 현상 때문일 수 있어!")