from __future__ import annotations

import os
import argparse
import json
import math
import re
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


def pick_first_from_dict(obj: Dict[str, Any], candidates: Sequence[str]) -> Any:
    for key in candidates:
        if key in obj and obj[key] is not None:
            return obj[key]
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


def combine_title_body(title: str, body: str) -> str:
    title = normalize_text(title)
    body = normalize_text(body)
    if title and body:
        if title == body:
            return title
        return f"{title} {body}"
    return title or body


def safe_int(value: Any, default: int = 0) -> int:
    if value is None:
        return default
    if isinstance(value, float) and math.isnan(value):
        return default
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSONL at {path}:{line_num}") from e


def batchify(items: List[Any], batch_size: int) -> Iterable[List[Any]]:
    for i in range(0, len(items), batch_size):
        yield items[i:i + batch_size]


def dump_json(path: Path, obj: Dict[str, Any]) -> None:
    ensure_parent(path)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def topk_indices_desc(scores: np.ndarray, k: int) -> np.ndarray:
    """
    Return indices of top-k scores in descending order.
    """
    if scores.ndim != 1:
        raise ValueError(f"scores must be 1D, got shape={scores.shape}")

    n = scores.shape[0]
    if n == 0 or k <= 0:
        return np.empty((0,), dtype=np.int64)

    if n <= k:
        return np.argsort(-scores)

    top_idx = np.argpartition(-scores, k - 1)[:k]
    top_idx = top_idx[np.argsort(-scores[top_idx])]
    return top_idx

def load_completed_query_ids_from_jsonl(path: Path) -> Tuple[set[str], int]:
    """
    Read completed query_ids from an existing JSONL file.
    Stops at the first malformed line.
    """
    completed: set[str] = set()
    valid_lines = 0

    if not path.exists():
        return completed, valid_lines

    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                print(f"[resume] ignoring malformed line at {path}:{line_num}")
                break

            qid = normalize_text(obj.get("query_id"))
            if qid:
                completed.add(qid)
            valid_lines += 1

    return completed, valid_lines


def truncate_to_valid_jsonl_prefix(path: Path) -> int:
    """
    Truncate file to the last valid JSONL line.
    Useful when the previous run was interrupted mid-write.
    Returns the number of valid lines kept.
    """
    if not path.exists():
        return 0

    valid_offsets: List[int] = []
    offset = 0

    with path.open("rb") as f:
        for line in f:
            next_offset = offset + len(line)
            stripped = line.strip()
            if not stripped:
                offset = next_offset
                continue

            try:
                json.loads(stripped.decode("utf-8"))
                valid_offsets.append(next_offset)
                offset = next_offset
            except json.JSONDecodeError:
                break

    truncate_pos = valid_offsets[-1] if valid_offsets else 0

    with path.open("rb+") as f:
        f.truncate(truncate_pos)

    return len(valid_offsets)



# ----------------------------
# Query parsing
# ----------------------------

QUERY_ID_CANDS = ["id", "Id", "qid", "question_id", "sepqa_id"]
QUERY_TITLE_CANDS = ["query_title", "title", "Title"]
QUERY_BODY_CANDS = ["query", "text", "question", "Body", "body"]
QUERY_TS_CANDS = ["timestamp", "CreationDate", "creation_date"]


def parse_query_record(obj: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    qid = pick_first_from_dict(obj, QUERY_ID_CANDS)
    title = pick_first_from_dict(obj, QUERY_TITLE_CANDS)
    body = pick_first_from_dict(obj, QUERY_BODY_CANDS)
    ts = pick_first_from_dict(obj, QUERY_TS_CANDS)

    qid = normalize_text(qid)
    title = normalize_text(title)
    body = normalize_text(body)
    query_text = combine_title_body(title, body)
    timestamp_ms = to_epoch_ms(ts)

    if not qid or not query_text or timestamp_ms is None:
        return None

    return {
        "query_id": qid,
        "query_title": title,
        "query_body": body,
        "query_text": query_text,
        "query_timestamp_ms": int(timestamp_ms),
    }


def load_valid_queries(query_jsonl_path: Path) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    queries: List[Dict[str, Any]] = []
    stats = {
        "input_queries": 0,
        "valid_queries": 0,
        "skipped_bad_query": 0,
    }

    for obj in iter_jsonl(query_jsonl_path):
        stats["input_queries"] += 1
        parsed = parse_query_record(obj)
        if parsed is None:
            stats["skipped_bad_query"] += 1
            continue
        queries.append(parsed)
        stats["valid_queries"] += 1

    return queries, stats


# ----------------------------
# Metadata / vector loading
# ----------------------------

def load_meta_by_faiss_id(meta_jsonl_path: Path) -> Dict[int, Dict[str, Any]]:
    meta_by_faiss_id: Dict[int, Dict[str, Any]] = {}
    for obj in iter_jsonl(meta_jsonl_path):
        faiss_id = safe_int(obj.get("_faiss_id"), default=-1)
        if faiss_id < 0:
            continue
        meta_by_faiss_id[faiss_id] = obj
    return meta_by_faiss_id


def reconstruct_vectors_in_faiss_id_order(
    index: faiss.Index,
    meta_by_faiss_id: Dict[int, Dict[str, Any]],
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """
    Reconstruct all vectors in ascending _faiss_id order.

    Assumes the FAISS IDs created during indexing are contiguous integers
    starting from 0. That matches the indexing script we built earlier.
    """
    if not meta_by_faiss_id:
        raise RuntimeError("Empty metadata.")

    faiss_ids = sorted(meta_by_faiss_id.keys())
    expected = list(range(len(faiss_ids)))
    if faiss_ids != expected:
        raise RuntimeError(
            "FAISS IDs are not contiguous from 0..N-1. "
            "This script assumes the index was built by our indexing script."
        )

    vectors = []
    metas = []

    for fid in faiss_ids:
        vec = index.reconstruct(fid)
        vectors.append(np.asarray(vec, dtype=np.float32))
        metas.append(meta_by_faiss_id[fid])

    matrix = np.vstack(vectors).astype(np.float32)
    return matrix, metas


def build_answer_indexes(
    answers_metas: List[Dict[str, Any]],
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
    answer_by_doc_id: Dict[str, Dict[str, Any]] = {}
    answers_by_parent_qid: Dict[str, List[Dict[str, Any]]] = {}

    for meta in answers_metas:
        aid = str(meta.get("id", ""))
        parent_qid = str(meta.get("parent_question_id", ""))
        if not aid:
            continue

        answer_by_doc_id[aid] = meta
        answers_by_parent_qid.setdefault(parent_qid, []).append(meta)

    # question-path 확장용: accepted 먼저 따로 넣고, 나머지는 score 내림차순 / timestamp 오름차순
    for qid, answers in answers_by_parent_qid.items():
        answers.sort(
            key=lambda x: (
                -safe_int(x.get("score"), default=0),
                safe_int(x.get("timestamp_ms"), default=0),
                str(x.get("id", "")),
            )
        )

    return answer_by_doc_id, answers_by_parent_qid


def build_question_docid_index(
    question_metas: List[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    question_by_doc_id: Dict[str, Dict[str, Any]] = {}
    for meta in question_metas:
        qid = str(meta.get("id", ""))
        if qid:
            question_by_doc_id[qid] = meta
    return question_by_doc_id


def sort_vectors_and_metas_by_timestamp(
    vectors: np.ndarray,
    metas: List[Dict[str, Any]],
) -> Tuple[np.ndarray, List[Dict[str, Any]], np.ndarray]:
    timestamps = np.array([safe_int(m.get("timestamp_ms"), default=0) for m in metas], dtype=np.int64)
    order = np.argsort(timestamps, kind="stable")
    sorted_vectors = vectors[order]
    sorted_metas = [metas[i] for i in order]
    sorted_timestamps = timestamps[order]
    return sorted_vectors, sorted_metas, sorted_timestamps


# ----------------------------
# Strict semantic retrieval
# ----------------------------

def select_answer_path_strict(
    query_vec: np.ndarray,
    query_id: str,
    query_timestamp_ms: int,
    answer_vectors_sorted: np.ndarray,
    answer_metas_sorted: List[Dict[str, Any]],
    answer_timestamps_sorted: np.ndarray,
    topk: int,
) -> List[Dict[str, Any]]:
    end = int(np.searchsorted(answer_timestamps_sorted, query_timestamp_ms, side="left"))
    if end <= 0:
        return []

    prefix_metas = answer_metas_sorted[:end]
    prefix_vectors = answer_vectors_sorted[:end]

    eligible_idx = []
    for i, meta in enumerate(prefix_metas):
        parent_qid = str(meta.get("parent_question_id", ""))
        if parent_qid == query_id:
            continue
        eligible_idx.append(i)

    if not eligible_idx:
        return []

    eligible_idx = np.asarray(eligible_idx, dtype=np.int64)
    eligible_vectors = prefix_vectors[eligible_idx]

    # normalized vectors + normalized query => cosine similarity = dot product
    scores = eligible_vectors @ query_vec
    top_local = topk_indices_desc(scores, topk)

    results = []
    for rank, local_idx in enumerate(top_local.tolist(), start=1):
        prefix_idx = int(eligible_idx[local_idx])
        meta = prefix_metas[prefix_idx]

        results.append(
            {
                "id": str(meta.get("id", "")),
                "rank": rank,
                "score": float(scores[local_idx]),
                "timestamp_ms": safe_int(meta.get("timestamp_ms"), default=0),
                "parent_question_id": str(meta.get("parent_question_id", "")),
            }
        )

    return results


def select_question_path_strict(
    query_vec: np.ndarray,
    query_id: str,
    query_timestamp_ms: int,
    question_vectors_sorted: np.ndarray,
    question_metas_sorted: List[Dict[str, Any]],
    question_timestamps_sorted: np.ndarray,
    topk: int,
    require_answers: bool = True,
) -> List[Dict[str, Any]]:
    end = int(np.searchsorted(question_timestamps_sorted, query_timestamp_ms, side="left"))
    if end <= 0:
        return []

    prefix_metas = question_metas_sorted[:end]
    prefix_vectors = question_vectors_sorted[:end]

    eligible_idx = []
    for i, meta in enumerate(prefix_metas):
        qid = str(meta.get("id", ""))
        answer_count = safe_int(meta.get("answer_count"), default=0)

        if qid == query_id:
            continue
        if require_answers and answer_count <= 0:
            continue

        eligible_idx.append(i)

    if not eligible_idx:
        return []

    eligible_idx = np.asarray(eligible_idx, dtype=np.int64)
    eligible_vectors = prefix_vectors[eligible_idx]

    scores = eligible_vectors @ query_vec
    top_local = topk_indices_desc(scores, topk)

    results = []
    for rank, local_idx in enumerate(top_local.tolist(), start=1):
        prefix_idx = int(eligible_idx[local_idx])
        meta = prefix_metas[prefix_idx]

        results.append(
            {
                "id": str(meta.get("id", "")),
                "rank": rank,
                "score": float(scores[local_idx]),
                "timestamp_ms": safe_int(meta.get("timestamp_ms"), default=0),
                "answer_count": safe_int(meta.get("answer_count"), default=0),
                "accepted_answer_id": str(meta.get("accepted_answer_id", "")),
            }
        )

    return results


def expand_question_path_answers(
    question_path_questions: List[Dict[str, Any]],
    question_by_doc_id: Dict[str, Dict[str, Any]],
    answer_by_doc_id: Dict[str, Dict[str, Any]],
    answers_by_parent_qid: Dict[str, List[Dict[str, Any]]],
    query_timestamp_ms: int,
    per_question_answer_limit: int,
    always_include_accepted_answer: bool = True,
) -> List[Dict[str, Any]]:
    """
    For each retrieved question:
      1) include accepted answer first if available and temporally valid
      2) fill the rest with highest-score answers (tie -> earlier timestamp)
    """
    results: List[Dict[str, Any]] = []
    global_seen_answers = set()

    for q in question_path_questions:
        qid = str(q["id"])
        q_rank = int(q["rank"])
        q_score = float(q["score"])
        q_meta = question_by_doc_id.get(qid, {})

        chosen_for_this_question: List[Dict[str, Any]] = []

        if always_include_accepted_answer:
            accepted_aid = str(q_meta.get("accepted_answer_id", ""))
            if accepted_aid:
                accepted_meta = answer_by_doc_id.get(accepted_aid)
                if accepted_meta is not None:
                    aid = str(accepted_meta.get("id", ""))
                    ts = safe_int(accepted_meta.get("timestamp_ms"), default=-1)

                    if aid and ts >= 0 and ts < query_timestamp_ms and aid not in global_seen_answers:
                        chosen_for_this_question.append(
                            {
                                "id": aid,
                                "parent_question_id": qid,
                                "timestamp_ms": ts,
                                "score": safe_int(accepted_meta.get("score"), default=0),
                                "source_question_rank": q_rank,
                                "source_question_score": q_score,
                                "is_accepted_answer": True,
                            }
                        )
                        global_seen_answers.add(aid)

        for ans_meta in answers_by_parent_qid.get(qid, []):
            if len(chosen_for_this_question) >= per_question_answer_limit:
                break

            aid = str(ans_meta.get("id", ""))
            ts = safe_int(ans_meta.get("timestamp_ms"), default=-1)

            if not aid or ts < 0:
                continue
            if ts >= query_timestamp_ms:
                continue
            if aid in global_seen_answers:
                continue

            chosen_for_this_question.append(
                {
                    "id": aid,
                    "parent_question_id": qid,
                    "timestamp_ms": ts,
                    "score": safe_int(ans_meta.get("score"), default=0),
                    "source_question_rank": q_rank,
                    "source_question_score": q_score,
                    "is_accepted_answer": False,
                }
            )
            global_seen_answers.add(aid)

        results.extend(chosen_for_this_question)

    return results


# ----------------------------
# Split processing
# ----------------------------

def process_split(
    split_name: str,
    query_jsonl_path: Path,
    out_path: Path,
    model: SentenceTransformer,
    query_batch_size: int,
    answer_topk: int,
    question_topk: int,
    require_question_answers: bool,
    expand_question_answers_flag: bool,
    per_question_answer_limit: int,
    answer_vectors_sorted: np.ndarray,
    answer_metas_sorted: List[Dict[str, Any]],
    answer_timestamps_sorted: np.ndarray,
    question_vectors_sorted: np.ndarray,
    question_metas_sorted: List[Dict[str, Any]],
    question_timestamps_sorted: np.ndarray,
    answer_by_doc_id: Dict[str, Dict[str, Any]],
    answers_by_parent_qid: Dict[str, List[Dict[str, Any]]],
    question_by_doc_id: Dict[str, Dict[str, Any]],
    resume: bool = False,
    flush_every: int = 100,
    fsync_every: int = 500,
) -> Dict[str, Any]:
    ensure_parent(out_path)

    queries, qstats = load_valid_queries(query_jsonl_path)

    completed_query_ids: set[str] = set()

    if resume and out_path.exists():
        kept_lines = truncate_to_valid_jsonl_prefix(out_path)
        completed_query_ids, _ = load_completed_query_ids_from_jsonl(out_path)
        print(
            f"[{split_name}] resume mode: kept {kept_lines} valid lines, "
            f"found {len(completed_query_ids)} completed queries in {out_path}",
            flush=True,
        )

    remaining_queries = [q for q in queries if q["query_id"] not in completed_query_ids]

    stats = {
        "split": split_name,
        "input_queries": qstats["input_queries"],
        "valid_queries": qstats["valid_queries"],
        "already_completed_queries": len(completed_query_ids),
        "remaining_queries": len(remaining_queries),
        "written_queries": len(completed_query_ids),
        "newly_written_queries": 0,
        "skipped_bad_query": qstats["skipped_bad_query"],
        "answer_topk": answer_topk,
        "question_topk": question_topk,
        "total_answer_path_candidates": 0,
        "total_question_path_questions": 0,
        "total_question_path_answers": 0,
    }

    file_mode = "a" if resume and out_path.exists() else "w"

    # buffering=1: text mode line buffering
    with out_path.open(file_mode, encoding="utf-8", buffering=1) as fout:
        for batch in batchify(remaining_queries, query_batch_size):
            query_texts = [q["query_text"] for q in batch]

            query_embs = model.encode(
                query_texts,
                batch_size=query_batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            query_embs = np.asarray(query_embs, dtype=np.float32)

            for q, qvec in zip(batch, query_embs):
                query_id = q["query_id"]
                query_timestamp_ms = q["query_timestamp_ms"]

                answer_path = select_answer_path_strict(
                    query_vec=qvec,
                    query_id=query_id,
                    query_timestamp_ms=query_timestamp_ms,
                    answer_vectors_sorted=answer_vectors_sorted,
                    answer_metas_sorted=answer_metas_sorted,
                    answer_timestamps_sorted=answer_timestamps_sorted,
                    topk=answer_topk,
                )

                question_path_questions = select_question_path_strict(
                    query_vec=qvec,
                    query_id=query_id,
                    query_timestamp_ms=query_timestamp_ms,
                    question_vectors_sorted=question_vectors_sorted,
                    question_metas_sorted=question_metas_sorted,
                    question_timestamps_sorted=question_timestamps_sorted,
                    topk=question_topk,
                    require_answers=require_question_answers,
                )

                question_path_answers = []
                if expand_question_answers_flag:
                    question_path_answers = expand_question_path_answers(
                        question_path_questions=question_path_questions,
                        question_by_doc_id=question_by_doc_id,
                        answer_by_doc_id=answer_by_doc_id,
                        answers_by_parent_qid=answers_by_parent_qid,
                        query_timestamp_ms=query_timestamp_ms,
                        per_question_answer_limit=per_question_answer_limit,
                        always_include_accepted_answer=True,
                    )

                output = {
                    "query_id": query_id,
                    "query_timestamp_ms": query_timestamp_ms,
                    "query_title": q["query_title"],
                    "query_body": q["query_body"],
                    "answer_path": answer_path,
                    "question_path_questions": question_path_questions,
                    "question_path_answers": question_path_answers,
                }
                fout.write(json.dumps(output, ensure_ascii=False) + "\n")

                stats["written_queries"] += 1
                stats["newly_written_queries"] += 1
                stats["total_answer_path_candidates"] += len(answer_path)
                stats["total_question_path_questions"] += len(question_path_questions)
                stats["total_question_path_answers"] += len(question_path_answers)

                if stats["newly_written_queries"] % flush_every == 0:
                    fout.flush()

                if stats["newly_written_queries"] % fsync_every == 0:
                    fout.flush()
                    os.fsync(fout.fileno())

                if stats["newly_written_queries"] % 100 == 0:
                    print(
                        f"[{split_name}] new_processed={stats['newly_written_queries']} "
                        f"total_completed={stats['written_queries']} "
                        f"answer_cands={stats['total_answer_path_candidates']} "
                        f"question_cands={stats['total_question_path_questions']} "
                        f"question_answers={stats['total_question_path_answers']}",
                        flush=True,
                    )

        # 마지막에도 확실히 반영
        fout.flush()
        os.fsync(fout.fileno())

    return stats

# ----------------------------
# Main
# ----------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build strict temporal semantic candidates from FAISS indexes for SE-PQA."
    )

    parser.add_argument("--answers-faiss", type=str, required=True)
    parser.add_argument("--answers-meta-jsonl", type=str, required=True)
    parser.add_argument("--questions-faiss", type=str, required=True)
    parser.add_argument("--questions-meta-jsonl", type=str, required=True)

    parser.add_argument(
        "--split",
        type=str,
        required=True,
        choices=["train", "val", "test"],
        help="Which split to process",
    )
    parser.add_argument(
        "--query-jsonl",
        type=str,
        required=True,
        help="Path to the split JSONL file (e.g. train/data.jsonl)",
    )

    parser.add_argument("--out-dir", type=str, required=True)

    parser.add_argument(
        "--model-name",
        type=str,
        default="sentence-transformers/multi-qa-mpnet-base-cos-v1",
        help="SentenceTransformer model name or local path",
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--query-batch-size", type=int, default=128)
    parser.add_argument("--max-seq-length", type=int, default=256)

    parser.add_argument("--answer-topk", type=int, default=20)
    parser.add_argument("--question-topk", type=int, default=10)

    parser.add_argument("--require-question-answers", action="store_true")
    parser.add_argument("--expand-question-path-answers", action="store_true")
    parser.add_argument("--per-question-answer-limit", type=int, default=5)

    parser.add_argument("--resume", action="store_true")

    return parser.parse_args()

def main() -> None:
    args = parse_args()

    answers_faiss_path = Path(args.answers_faiss).resolve()
    answers_meta_path = Path(args.answers_meta_jsonl).resolve()
    questions_faiss_path = Path(args.questions_faiss).resolve()
    questions_meta_path = Path(args.questions_meta_jsonl).resolve()
    query_jsonl_path = Path(args.query_jsonl).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    required_paths = [
        answers_faiss_path,
        answers_meta_path,
        questions_faiss_path,
        questions_meta_path,
        query_jsonl_path,
    ]
    for p in required_paths:
        if not p.exists():
            raise FileNotFoundError(f"Required file not found: {p}")

    split_name = args.split
    out_path = out_dir / f"{split_name}_semantic_candidates.jsonl"

    print("Loading FAISS indexes...")
    answers_index = faiss.read_index(str(answers_faiss_path))
    questions_index = faiss.read_index(str(questions_faiss_path))

    print("Loading metadata...")
    answers_meta_by_faiss_id = load_meta_by_faiss_id(answers_meta_path)
    questions_meta_by_faiss_id = load_meta_by_faiss_id(questions_meta_path)

    print("Reconstructing vectors from FAISS indexes...")
    answer_vectors, answer_metas = reconstruct_vectors_in_faiss_id_order(
        answers_index, answers_meta_by_faiss_id
    )
    question_vectors, question_metas = reconstruct_vectors_in_faiss_id_order(
        questions_index, questions_meta_by_faiss_id
    )

    print("Building metadata indexes...")
    answer_by_doc_id, answers_by_parent_qid = build_answer_indexes(answer_metas)
    question_by_doc_id = build_question_docid_index(question_metas)

    print("Sorting vectors by timestamp...")
    answer_vectors_sorted, answer_metas_sorted, answer_timestamps_sorted = sort_vectors_and_metas_by_timestamp(
        answer_vectors, answer_metas
    )
    question_vectors_sorted, question_metas_sorted, question_timestamps_sorted = sort_vectors_and_metas_by_timestamp(
        question_vectors, question_metas
    )

    print("Loading encoder model...")
    model = SentenceTransformer(args.model_name, device=args.device)
    if args.device is not None and args.device.startswith("cuda"):
        model.half()
    model.max_seq_length = args.max_seq_length

    print(f"Processing split={split_name} from {query_jsonl_path}")
    stats = process_split(
        split_name=split_name,
        query_jsonl_path=query_jsonl_path,
        out_path=out_path,
        model=model,
        query_batch_size=args.query_batch_size,
        answer_topk=args.answer_topk,
        question_topk=args.question_topk,
        require_question_answers=args.require_question_answers,
        expand_question_answers_flag=args.expand_question_path_answers,
        per_question_answer_limit=args.per_question_answer_limit,
        answer_vectors_sorted=answer_vectors_sorted,
        answer_metas_sorted=answer_metas_sorted,
        answer_timestamps_sorted=answer_timestamps_sorted,
        question_vectors_sorted=question_vectors_sorted,
        question_metas_sorted=question_metas_sorted,
        question_timestamps_sorted=question_timestamps_sorted,
        answer_by_doc_id=answer_by_doc_id,
        answers_by_parent_qid=answers_by_parent_qid,
        question_by_doc_id=question_by_doc_id,
        resume=args.resume,
    )

    all_stats = {
        "split": split_name,
        "model_name": args.model_name,
        "device": args.device,
        "query_batch_size": args.query_batch_size,
        "max_seq_length": args.max_seq_length,
        "answer_topk": args.answer_topk,
        "question_topk": args.question_topk,
        "require_question_answers": args.require_question_answers,
        "expand_question_path_answers": args.expand_question_path_answers,
        "per_question_answer_limit": args.per_question_answer_limit,
        "resume": args.resume,
        "inputs": {
            "answers_faiss": str(answers_faiss_path),
            "answers_meta_jsonl": str(answers_meta_path),
            "questions_faiss": str(questions_faiss_path),
            "questions_meta_jsonl": str(questions_meta_path),
            "query_jsonl": str(query_jsonl_path),
        },
        "corpus_sizes": {
            "answers": int(answer_vectors.shape[0]),
            "questions": int(question_vectors.shape[0]),
            "embedding_dim": int(answer_vectors.shape[1]),
        },
        "output_path": str(out_path),
        "stats": stats,
    }

    stats_path = out_dir / f"{split_name}_semantic_candidate_stats.json"
    dump_json(stats_path, all_stats)

    print("=" * 80)
    print("Done.")
    print(f"output: {out_path}")
    print(f"stats : {stats_path}")
    print("=" * 80)
    print(json.dumps(all_stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
