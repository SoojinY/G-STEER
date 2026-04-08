import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


# ----------------------------
# Utility
# ----------------------------

def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    text = str(value).replace("\x00", " ").strip()
    text = re.sub(r"\s+", " ", text)
    return text


def pick_first_from_row(row: pd.Series, candidates: Sequence[str]) -> Any:
    for key in candidates:
        if key in row.index:
            value = row[key]
            if value is not None and not (isinstance(value, float) and math.isnan(value)):
                return value
    return None


def guess_epoch_ms(n: int) -> Optional[int]:
    abs_n = abs(n)
    if abs_n == 0:
        return 0
    if abs_n >= 10**18:   # ns
        return n // 1_000_000
    if abs_n >= 10**15:   # us
        return n // 1_000
    if abs_n >= 10**12:   # ms
        return n
    if abs_n >= 10**9:    # s
        return n * 1000
    return None


def to_epoch_ms(value: Any) -> Optional[int]:
    if value is None:
        return None

    if isinstance(value, float):
        if math.isnan(value):
            return None
        return guess_epoch_ms(int(value))

    if isinstance(value, int):
        return guess_epoch_ms(value)

    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        if re.fullmatch(r"-?\d+", s):
            return guess_epoch_ms(int(s))
        dt = pd.to_datetime(s, utc=True, errors="coerce")
        if pd.isna(dt):
            return None
        return int(dt.value // 10**6)

    dt = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(dt):
        return None
    return int(dt.value // 10**6)


def safe_int(value: Any, default: int = 0) -> int:
    if value is None:
        return default
    if isinstance(value, float) and math.isnan(value):
        return default
    try:
        return int(float(value))
    except (ValueError, TypeError):
        return default


def combine_title_body(title: str, body: str) -> str:
    title = normalize_text(title)
    body = normalize_text(body)
    if title and body:
        if title == body:
            return title
        return f"{title} {body}"
    return title or body


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def dump_json(path: Path, obj: Dict[str, Any]) -> None:
    ensure_parent(path)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def set_csv_field_size_limit() -> None:
    max_int = sys.maxsize
    while True:
        try:
            csv.field_size_limit(max_int)
            break
        except OverflowError:
            max_int //= 10


def iter_csv_chunks(path: Path, chunksize: int = 50000) -> Iterable[pd.DataFrame]:
    set_csv_field_size_limit()
    yield from pd.read_csv(
        path,
        engine="python",
        encoding="utf-8",
        dtype=str,
        keep_default_na=False,
        chunksize=chunksize,
        on_bad_lines="error",
    )


# ----------------------------
# Column candidates
# ----------------------------

# answer.csv
ANSWER_ID_CANDS = ["Id", "ID", "id"]
ANSWER_TEXT_CANDS = ["Text"]
ANSWER_CREATION_CANDS = ["CreationDate", "creation_date"]
ANSWER_PARENT_CANDS = ["ParentID", "ParentId", "parent_id"]
ANSWER_SCORE_CANDS = ["Score", "score"]

# question.csv
QUESTION_ID_CANDS = ["Id", "ID", "id"]
QUESTION_TITLE_CANDS = ["Title", "title"]
QUESTION_BODY_CANDS = ["Body", "body"]
QUESTION_TS_CANDS = ["CreationDate", "creation_date"]
QUESTION_ANS_CNTS = ["AnswerCount", "answer_count"]
QUESTION_ACCEPTED_ANSWER_CANDS = ["AcceptedAnswerId", "AcceptedAnswerID", "accepted_answer_id"]


# ----------------------------
# Record builders
# ----------------------------

def extract_answer_records(chunk: pd.DataFrame) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []

    for _, row in chunk.iterrows():
        doc_id = pick_first_from_row(row, ANSWER_ID_CANDS)
        text = pick_first_from_row(row, ANSWER_TEXT_CANDS)
        creation = pick_first_from_row(row, ANSWER_CREATION_CANDS)
        parent_qid = pick_first_from_row(row, ANSWER_PARENT_CANDS)
        answer_score = pick_first_from_row(row, ANSWER_SCORE_CANDS)

        doc_id = normalize_text(doc_id)
        text = normalize_text(text)
        timestamp_ms = to_epoch_ms(creation)

        if not doc_id or not text or timestamp_ms is None:
            continue

        records.append(
            {
                "doc_id": doc_id,
                "text_for_embedding": text,
                "meta": {
                    "id": doc_id,
                    "timestamp_ms": int(timestamp_ms),
                    "parent_question_id": "" if parent_qid is None else str(parent_qid),
                    "score": safe_int(answer_score, default=0),
                    "source_type": "answer",
                },
            }
        )

    return records


def extract_question_records(chunk: pd.DataFrame) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []

    for _, row in chunk.iterrows():
        qid = pick_first_from_row(row, QUESTION_ID_CANDS)
        title = pick_first_from_row(row, QUESTION_TITLE_CANDS)
        body = pick_first_from_row(row, QUESTION_BODY_CANDS)
        creation = pick_first_from_row(row, QUESTION_TS_CANDS)
        answer_count = pick_first_from_row(row, QUESTION_ANS_CNTS)
        accepted_answer_id = pick_first_from_row(row, QUESTION_ACCEPTED_ANSWER_CANDS)

        qid = normalize_text(qid)
        title = normalize_text(title)
        body = normalize_text(body)
        combined_text = combine_title_body(title, body)
        timestamp_ms = to_epoch_ms(creation)

        if not qid or not combined_text or timestamp_ms is None:
            continue

        records.append(
            {
                "doc_id": qid,
                "text_for_embedding": combined_text,
                "meta": {
                    "id": qid,
                    "title": title,
                    "body": body,
                    "timestamp_ms": int(timestamp_ms),
                    "answer_count": safe_int(answer_count, default=0),
                    "accepted_answer_id": "" if accepted_answer_id is None else str(accepted_answer_id),
                    "source_type": "question",
                },
            }
        )

    return records

# ----------------------------
# Index builder
# ----------------------------

def build_faiss_index_from_csv(
    csv_path: Path,
    out_index_path: Path,
    out_meta_path: Path,
    model: SentenceTransformer,
    kind: str,
    batch_size: int = 128,
    chunksize: int = 50000,
) -> Dict[str, Any]:
    if kind not in {"answer", "question"}:
        raise ValueError(f"Unsupported kind: {kind}")

    ensure_parent(out_index_path)
    ensure_parent(out_meta_path)

    index: Optional[faiss.IndexIDMap2] = None
    next_faiss_id = 0

    stats = {
        "kind": kind,
        "csv_path": str(csv_path),
        "input_rows": 0,
        "valid_docs": 0,
        "written_vectors": 0,
        "embedding_dim": None,
    }

    extractor = extract_answer_records if kind == "answer" else extract_question_records

    with out_meta_path.open("w", encoding="utf-8") as meta_f:
        for chunk in iter_csv_chunks(csv_path, chunksize=chunksize):
            stats["input_rows"] += int(len(chunk))

            records = extractor(chunk)
            if not records:
                continue

            texts = [r["text_for_embedding"] for r in records]

            emb = model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=True,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )

            emb = np.asarray(emb, dtype=np.float32)

            if emb.ndim != 2 or emb.shape[0] != len(records):
                raise RuntimeError(f"Unexpected embedding shape: {emb.shape}")

            if index is None:
                dim = int(emb.shape[1])
                base_index = faiss.IndexFlatIP(dim)  # exact search on normalized vectors
                index = faiss.IndexIDMap2(base_index)
                stats["embedding_dim"] = dim

            faiss_ids = np.arange(next_faiss_id, next_faiss_id + len(records), dtype=np.int64)
            index.add_with_ids(emb, faiss_ids)

            for faiss_id, record in zip(faiss_ids, records):
                meta = dict(record["meta"])
                meta["_faiss_id"] = int(faiss_id)
                meta_f.write(json.dumps(meta, ensure_ascii=False) + "\n")

            next_faiss_id += len(records)
            stats["valid_docs"] += len(records)
            stats["written_vectors"] = int(index.ntotal)

    if index is None:
        raise RuntimeError(f"No valid documents were indexed from: {csv_path}")

    faiss.write_index(index, str(out_index_path))
    return stats


# ----------------------------
# Main
# ----------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build FAISS semantic indexes for SE-PQA.")
    parser.add_argument("--answers-csv", type=str, required=True, help="Path to answers.csv")
    parser.add_argument("--questions-csv", type=str, required=True, help="Path to questions.csv")
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory")
    parser.add_argument(
        "--model-name",
        type=str,
        default="sentence-transformers/multi-qa-mpnet-base-cos-v1",
        help="SentenceTransformer model name or local path",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help='Device for SentenceTransformer, e.g. "cuda", "cpu"',
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--chunksize", type=int, default=50000)
    return parser.parse_args()

def main() -> None:
    args = parse_args()

    answers_csv = Path(args.answers_csv).resolve()
    questions_csv = Path(args.questions_csv).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not answers_csv.exists():
        raise FileNotFoundError(f"answers.csv not found: {answers_csv}")
    if not questions_csv.exists():
        raise FileNotFoundError(f"questions.csv not found: {questions_csv}")

    model = SentenceTransformer(args.model_name, device=args.device)
    if args.device is not None and args.device.startswith("cuda"):
        model.half()   

    answers_index_path = out_dir / "answers.faiss"
    answers_meta_path = out_dir / "answers_meta.jsonl"
    questions_index_path = out_dir / "questions.faiss"
    questions_meta_path = out_dir / "questions_meta.jsonl"
    stats_path = out_dir / "semantic_index_stats.json"

    answer_stats = build_faiss_index_from_csv(
    csv_path=answers_csv,
    out_index_path=answers_index_path,
    out_meta_path=answers_meta_path,
    model=model,
    kind="answer",
    batch_size=args.batch_size,
    chunksize=args.chunksize,
)

    # question_stats = build_faiss_index_from_csv(
    #     csv_path=questions_csv,
    #     out_index_path=questions_index_path,
    #     out_meta_path=questions_meta_path,
    #     model=model,
    #     kind="question",
    #     batch_size=args.batch_size,
    #     chunksize=args.chunksize
    # )

    stats = {
        "model_name": args.model_name,
        "device": args.device,
        "batch_size": args.batch_size,
        "chunksize": args.chunksize,
        "outputs": {
            "answers_index": str(answers_index_path),
            "answers_meta": str(answers_meta_path),
            # "questions_index": str(questions_index_path),
            # "questions_meta": str(questions_meta_path),
        },
        "answer_stats": answer_stats,
        # "question_stats": question_stats,
    }
    dump_json(stats_path, stats)

    print("=" * 80)
    print("Done.")
    print(f"answers.faiss              -> {answers_index_path}")
    print(f"answers_meta.jsonl         -> {answers_meta_path}")
    # print(f"questions.faiss            -> {questions_index_path}")
    # print(f"questions_meta.jsonl       -> {questions_meta_path}")
    print(f"semantic_index_stats.json  -> {stats_path}")
    print("=" * 80)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()