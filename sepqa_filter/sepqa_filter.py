import pandas as pd
import os


path_filtered = "/lustre/soojiny/sepqa_filter"
path_lampqa = "/lustre/soojiny/lampqa/data"
domains = ["Art_and_Entertainment", "Lifestyle_and_Personal_Development", "Society_and_Culture"]
splits = ["train.json", "test.json", "validation.json"]

path_sepqa = "/lustre/soojiny/sepqa/SE-PQA/answer_retrieval"
sepqa = []
sepqa.append(pd.read_json(f"{path_sepqa}/train/queries.jsonl", lines=True)) 
print("SE-PQA train entries:", len(sepqa[-1]))
sepqa.append(pd.read_json(f"{path_sepqa}/test/queries.jsonl", lines=True)) 
print("SE-PQA test entries:", len(sepqa[-1]))
sepqa.append(pd.read_json(f"{path_sepqa}/val/queries.jsonl", lines=True)) 
print("SE-PQA validation entries:", len(sepqa[-1]))
se = pd.concat(sepqa, ignore_index=True)  # SE-PQA의 train, test, validation 데이터를 하나의 DataFrame으로 합치기
print("Total SE-PQA entries:", len(se))
print(se.head())
print("\n\n")


for domain in domains:
    os.makedirs(f"{path_filtered}/{domain}", exist_ok=True)
    for split in splits:
        lamp = pd.read_json(f"{path_lampqa}/{domain}/{split}", lines=False)
        print(domain, split, "=== original lamp:", len(lamp))

        lamp["question"] = lamp["question"].astype(str)
        lamp["id"] = lamp["id"].astype(str)

        # 기본: question이 유니크하다고 가정 (가장 흔한 케이스)
        q2id = dict(zip(lamp["question"], lamp["id"]))

        matched = se[se["title"].astype(str).isin(q2id.keys())].copy()
        matched["lamp_qa_id"] = matched["title"].astype(str).map(q2id)

        # (3) 매칭된 결과에서 lamp_qa_id가 중복으로 붙은 케이스 = se title 중복이 매칭된 케이스
        dup_lamp_ids = matched["lamp_qa_id"].value_counts()
        dup_lamp_ids = dup_lamp_ids[dup_lamp_ids > 1].reset_index()
        dup_lamp_ids.columns = ["lamp_qa_id", "matched_cnt"]
        dup_lamp_ids.to_csv(f"{path_filtered}/{domain}/__{split.replace('.json','')}_dup_lamp_qa_id_in_matched.csv", index=False)


        # (옵션) 필터된 SE-PQA 전체를 저장
        matched.to_json(f"{path_filtered}/{domain}/{split}", orient="records", lines=True, force_ascii=False)
        print(domain, split, "matched:", len(matched), "unique lamp ids:", matched["lamp_qa_id"].nunique(),"\n")
