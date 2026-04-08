import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score
import umap

# =========================
# Config
# =========================

# EMB_MODEL = "intfloat/e5-large-v2"   # <- 업그레이드 포인트
EMB_MODEL = "BAAI/bge-large-en-v1.5" 
INPUT_FILE = "annotation_results_fullwiki_validation_deepseek.jsonl" 
RANDOM_STATE = 42
MAX_POINTS_PLOT = 20000
N_PERMUTATION = 200  # permutation test 반복 수 (시간 vs 안정성 trade-off)

# =========================
# 1) Load data
# =========================
print("Loading data...")
questions, personas = [], []
with open(INPUT_FILE, "r", encoding="utf-8") as f:
    for line in f:
        item = json.loads(line)
        questions.append(item["question"])
        personas.append(item["persona"])

df = pd.DataFrame({"question": questions, "persona": personas})
print(f"Loaded {len(df)} rows. #personas={df['persona'].nunique()}")

# Optional: drop rare personas (silhouette/linear probe가 불안정할 때)
# min_count = 5
# counts = df["persona"].value_counts()
# keep = counts[counts >= min_count].index
# df = df[df["persona"].isin(keep)].reset_index(drop=True)

# =========================
# 2) Embed with E5 (English-only)
# E5 best practice: prefix with "query: "
# =========================
print("Encoding questions with bge...")
model = SentenceTransformer(EMB_MODEL)

texts = ["query: " + q for q in df["question"].tolist()]
embeddings = model.encode(
    texts,
    show_progress_bar=True,
    normalize_embeddings=True,   # 중요: cosine 기반 분석 안정화
    batch_size=128
).astype(np.float32)

# =========================
# 3) Label encode
# =========================
le = LabelEncoder()
y = le.fit_transform(df["persona"].astype(str))
labels = le.classes_
print("Personas:", list(labels))

# =========================
# 4) Separability metrics (in high-dim)
# =========================
print("\n[High-dim separability metrics]")
try:
    sil = silhouette_score(embeddings, y, metric="cosine")
    dbi = davies_bouldin_score(embeddings, y)
    print(f"silhouette(cosine): {sil:.4f}  (higher=better)")
    print(f"Davies–Bouldin:     {dbi:.4f}  (lower=better)")
except Exception as e:
    print("[WARN] metric computation failed:", e)

# =========================
# 5) Linear probe (can we predict persona from question embedding?)
# This is often more informative than KMeans.
# =========================
print("\n[Linear probe: 5-fold CV accuracy]")
clf = LogisticRegression(
    max_iter=2000,
    n_jobs=-1,
    class_weight="balanced"
)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
scores = cross_val_score(clf, embeddings, y, cv=cv, scoring="accuracy")
print(f"Accuracy: mean={scores.mean():.4f}, std={scores.std():.4f}")

# =========================
# 6) Permutation test for probe accuracy (is it better than chance?)
# =========================
print("\n[Permutation test on probe accuracy]")
rng = np.random.default_rng(RANDOM_STATE)
base = scores.mean()

perm_scores = []
for _ in range(N_PERMUTATION):
    y_perm = rng.permutation(y)
    s = cross_val_score(clf, embeddings, y_perm, cv=cv, scoring="accuracy").mean()
    perm_scores.append(s)

perm_scores = np.array(perm_scores)
p_value = (np.sum(perm_scores >= base) + 1) / (len(perm_scores) + 1)
print(f"Base acc: {base:.4f}")
print(f"Permuted acc mean: {perm_scores.mean():.4f} (max={perm_scores.max():.4f})")
print(f"p-value (>= base): {p_value:.4f}")

# =========================
# 7) UMAP 2D projection (for visualization only)
# =========================
print("\nRunning UMAP...")
reducer = umap.UMAP(
    n_neighbors=15,
    min_dist=0.1,
    n_components=2,
    metric="cosine",
    random_state=RANDOM_STATE
)
emb2d = reducer.fit_transform(embeddings)
df["x"] = emb2d[:, 0]
df["y"] = emb2d[:, 1]

# Plot by persona (subsample for speed)
def plot_by_label(df, label_col, title, out_path):
    plot_df = df
    if len(df) > MAX_POINTS_PLOT:
        plot_df = df.sample(MAX_POINTS_PLOT, random_state=RANDOM_STATE)

    plt.figure(figsize=(12, 10))
    for lab in sorted(plot_df[label_col].unique()):
        sub = plot_df[plot_df[label_col] == lab]
        plt.scatter(sub["x"], sub["y"], s=8, alpha=0.65, label=str(lab))
    plt.title(title)
    plt.xticks([])
    plt.yticks([])
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9, frameon=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=250)
    plt.close()
    print("Saved:", out_path)

plot_by_label(df, "persona", f"UMAP of {EMB_MODEL} embeddings (colored by persona)", f"umap_by_persona_{EMB_MODEL.replace('/', '_')}.png")

# =========================
# 8) Persona centroid analysis (which personas are close/far?)
# =========================
print("\n[Centroid distance analysis]")
centroids = {}
for lab in labels:
    idx = df["persona"].values == lab
    centroids[lab] = embeddings[idx].mean(axis=0)

# cosine distance matrix
def cosine_dist(a, b, eps=1e-8):
    a = a / (np.linalg.norm(a) + eps)
    b = b / (np.linalg.norm(b) + eps)
    return 1.0 - float(np.dot(a, b))

dist_mat = np.zeros((len(labels), len(labels)), dtype=np.float32)
for i, la in enumerate(labels):
    for j, lb in enumerate(labels):
        dist_mat[i, j] = cosine_dist(centroids[la], centroids[lb])

dist_df = pd.DataFrame(dist_mat, index=labels, columns=labels)
dist_df.to_csv("persona_centroid_cosine_distance.csv")
print("Saved: persona_centroid_cosine_distance.csv")

# =========================
# 9) "Most ambiguous questions" (closest competing personas)
# =========================
print("\n[Most ambiguous questions]")
# For each question, compute cosine similarity to each centroid and check margin
centroid_stack = np.stack([centroids[lab] for lab in labels], axis=0)
# embeddings already normalized -> cosine sim = dot
sims = embeddings @ centroid_stack.T  # [N, C]
top1 = sims.argmax(axis=1)
top2 = np.argsort(-sims, axis=1)[:, 1]
margin = sims[np.arange(len(df)), top1] - sims[np.arange(len(df)), top2]

df["pred_persona_by_centroid"] = [labels[i] for i in top1]
df["margin"] = margin

# 작은 margin = 애매
amb = df.sort_values("margin", ascending=True).head(30)[["question", "persona", "pred_persona_by_centroid", "margin"]]
amb.to_csv("most_ambiguous_questions.csv", index=False)
print("Saved: most_ambiguous_questions.csv (top-30)")

# =========================
# 10) Optional: KMeans scan (NOT forcing k=8)
# =========================
print("\n[KMeans scan]")
k_results = []
for k in range(2, min(21, len(df))):
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init="auto")
    pred = km.fit_predict(embeddings)
    ch = calinski_harabasz_score(embeddings, pred)
    k_results.append((k, km.inertia_, ch))

k_df = pd.DataFrame(k_results, columns=["k", "inertia", "calinski_harabasz"])
k_df.to_csv("kmeans_scan.csv", index=False)
print("Saved: kmeans_scan.csv")

# quick plot for CH score
plt.figure(figsize=(7, 4))
plt.plot(k_df["k"], k_df["calinski_harabasz"], marker="o")
plt.title("KMeans scan: Calinski-Harabasz vs k")
plt.xlabel("k")
plt.ylabel("CH score (higher=better)")
plt.tight_layout()
plt.savefig("kmeans_scan_ch.png", dpi=250)
plt.close()
print("Saved: kmeans_scan_ch.png")

print("\nDone. Check PNG/CSV outputs.")