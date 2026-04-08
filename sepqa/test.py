import pandas as pd
filenm = "answers.csv"

df = pd.read_csv(filenm)
target_ids = ["writers_36728", "workplace_122126", "travel_161339", "gaming_372976"]

filtered = df[df["Id"].astype("string").isin(target_ids)]
print(filtered)                       # 전부 보기
out_path = "filtered_by_id.csv"
filtered.to_csv(out_path, index=False, encoding="utf-8-sig")  # 엑셀/한글 호환 좋음

print("saved:", out_path, "rows:", filtered.shape[0])