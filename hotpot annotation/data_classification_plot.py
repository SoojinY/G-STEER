import pandas as pd
import matplotlib.pyplot as plt
import json
import os

# 파일 리스트 설정
MODEL_NAME = "deepseek"
FILE_VAL = f"annotation_results_fullwiki_validation_{MODEL_NAME}_v2.jsonl"
FILE_TRAIN = f"annotation_results_fullwiki_train_{MODEL_NAME}_v2.jsonl"

def load_data(file_path):
    print(f"Loading data from {file_path}...")
    data = []
    if not os.path.exists(file_path):
        print(f"Warning: {file_path} not found.")
        return pd.DataFrame()
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line))
    return pd.DataFrame(data)

def draw_plots(df, prefix):
    if df.empty:
        return

    output_persona = f"persona_distribution_{prefix}.png"
    output_facet = f"facet_distribution_{prefix}.png"

    # ==========================================
    # 1. 페르소나 분포 막대 그래프
    # ==========================================
    print(f"[{prefix}] Generating Persona Distribution chart...")
    persona_counts = df['persona'].value_counts().sort_index()
    total_persona = persona_counts.sum()

    plt.figure(figsize=(12, 7))
    bars = plt.bar(persona_counts.index, persona_counts.values, color='cornflowerblue', edgecolor='black')

    for bar in bars:
        yval = bar.get_height()
        percentage = (yval / total_persona) * 100 if total_persona > 0 else 0
        plt.text(bar.get_x() + bar.get_width()/2, yval + (total_persona * 0.01), 
                 f'{int(yval)}\n({percentage:.1f}%)', 
                 ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.title(f'Persona Distribution ({prefix})', fontsize=16, pad=20)
    plt.xlabel('Persona', fontsize=12)
    plt.ylabel('Count', fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.ylim(0, max(persona_counts.values) * 1.15 if not persona_counts.empty else 10)

    plt.tight_layout()
    plt.savefig(output_persona, dpi=300)
    plt.close()

    # ==========================================
    # 2. Facet 별 1:1 비교 그래프
    # ==========================================
    print(f"[{prefix}] Generating Facet Distribution chart...")
    valid_results = df['result'].apply(lambda x: x if isinstance(x, dict) else {})
    df_facets = pd.DataFrame(valid_results.tolist())

    facets_config = {
        "Entity Specificity": ["General", "Specialist"],
        "Inquiry Complexity": ["Fact-Seeker", "Analyzer"],
        "Knowledge Gap Type": ["Informed", "Uninformed"]
    }

    fig, axes = plt.subplots(1, 3, figsize=(18, 7))

    for i, (facet, target_categories) in enumerate(facets_config.items()):
        if facet in df_facets.columns:
            counts = df_facets[facet].apply(lambda x: str(x).strip()).value_counts()
            valid_counts = counts.reindex(target_categories).fillna(0)
            total_facet = valid_counts.sum()
            
            axes[i].bar(valid_counts.index, valid_counts.values, color=['#4C72B0', '#DD8452'], edgecolor='black', width=0.5)
            axes[i].set_title(f"{facet}", fontsize=15, pad=20, fontweight='bold')
            axes[i].set_ylabel('Count', fontsize=12)
            axes[i].grid(axis='y', linestyle='--', alpha=0.7)
            
            max_val = max(valid_counts.values) if total_facet > 0 else 1
            axes[i].set_ylim(0, max_val * 1.2)
            
            for j, val in enumerate(valid_counts.values):
                percentage = (val / total_facet) * 100 if total_facet > 0 else 0
                axes[i].text(j, val + (max_val * 0.02), 
                             f'{int(val)}\n({percentage:.1f}%)', 
                             ha='center', va='bottom', fontsize=11, fontweight='bold')

    plt.suptitle(f"Facet Distribution ({prefix})", fontsize=20, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_facet, dpi=300)
    plt.close()
    print(f"[{prefix}] Done!")

# --- 메인 실행 흐름 ---

# 1. 각 데이터 로드
df_val = load_data(FILE_VAL)
df_train = load_data(FILE_TRAIN)

# 2. 개별 플로팅 (4장)
draw_plots(df_val, f"{MODEL_NAME}_validation")
draw_plots(df_train, f"{MODEL_NAME}_train")

# 3. 데이터 합치기
print("\nCombining datasets...")
df_combined = pd.concat([df_val, df_train], ignore_index=True)

# 4. 합친 데이터 플로팅 (2장)
draw_plots(df_combined, f"{MODEL_NAME}_combined")

print("\nAll 6 visualizations complete! 🚀")