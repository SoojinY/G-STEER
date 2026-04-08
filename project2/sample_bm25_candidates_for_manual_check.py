from __future__ import annotations

import argparse
import csv
import html
import json
import math
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

import pandas as pd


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


def combine_title_body(title: Any, body: Any) -> str:
    title = normalize_text(title)
    body = normalize_text(body)
    if title and body:
        if title == body:
            return title
        return f"{title} {body}"
    return title or body


def pick_first_from_dict(obj: Dict[str, Any], candidates: Sequence[str]) -> Any:
    for key in candidates:
        if key in obj and obj[key] is not None:
            return obj[key]
    return None


def pick_first_from_row(row: pd.Series, candidates: Sequence[str]) -> Any:
    for key in candidates:
        if key in row.index:
            value = row[key]
            if value is not None and not (isinstance(value, float) and math.isnan(value)):
                return value
    return None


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


def shorten_text(text: str, max_len: int = 1200) -> str:
    text = normalize_text(text)
    if len(text) <= max_len:
        return text
    return text[:max_len] + " ..."


# ----------------------------
# Column candidates
# ----------------------------

QUESTION_ID_CANDS = ["Id", "ID", "id"]
QUESTION_TITLE_CANDS = ["Title", "title"]
QUESTION_BODY_CANDS = ["Body", "body"]
QUESTION_ACCEPTED_ANSWER_CANDS = ["AcceptedAnswerId", "AcceptedAnswerID", "accepted_answer_id"]

ANSWER_ID_CANDS = ["Id", "ID", "id"]
ANSWER_TEXT_CANDS = ["Text", "text"]


# ----------------------------
# Candidate helpers
# ----------------------------

def get_query_id(obj: Dict[str, Any]) -> str:
    return normalize_text(pick_first_from_dict(obj, ["query_id", "id", "Id", "sepqa_id"]))


def get_query_text(obj: Dict[str, Any]) -> str:
    title = pick_first_from_dict(obj, ["query_title", "title", "Title"])
    body = pick_first_from_dict(obj, ["query_body", "query", "text", "Body", "body"])
    return combine_title_body(title, body)


def get_answer_path_candidates(obj: Dict[str, Any]) -> List[Dict[str, Any]]:
    value = pick_first_from_dict(obj, ["answer_path_cand", "answer_path"])
    if isinstance(value, list):
        return value
    return []


def get_question_path_candidates(obj: Dict[str, Any]) -> List[Dict[str, Any]]:
    value = pick_first_from_dict(obj, ["question_path_cand", "question_path_answers", "question_path"])
    if isinstance(value, list):
        return value
    return []


def get_candidate_id(cand: Dict[str, Any]) -> str:
    return normalize_text(pick_first_from_dict(cand, ["id", "Id"]))


# ----------------------------
# Load required metadata/texts
# ----------------------------

def collect_needed_ids_from_candidates(candidate_jsonl: Path) -> Dict[str, Set[str]]:
    query_ids: Set[str] = set()
    answer_ids: Set[str] = set()

    for obj in iter_jsonl(candidate_jsonl):
        qid = get_query_id(obj)
        if qid:
            query_ids.add(qid)

        for cand in get_answer_path_candidates(obj):
            cid = get_candidate_id(cand)
            if cid:
                answer_ids.add(cid)

        for cand in get_question_path_candidates(obj):
            cid = get_candidate_id(cand)
            if cid:
                answer_ids.add(cid)

    return {
        "query_ids": query_ids,
        "answer_ids": answer_ids,
    }


def load_question_meta(
    questions_csv: Path,
    target_query_ids: Set[str],
    chunksize: int = 50000,
) -> Dict[str, Dict[str, str]]:
    out: Dict[str, Dict[str, str]] = {}

    for chunk in iter_csv_chunks(questions_csv, chunksize=chunksize):
        for _, row in chunk.iterrows():
            qid = normalize_text(pick_first_from_row(row, QUESTION_ID_CANDS))
            if not qid or qid not in target_query_ids:
                continue

            title = normalize_text(pick_first_from_row(row, QUESTION_TITLE_CANDS))
            body = normalize_text(pick_first_from_row(row, QUESTION_BODY_CANDS))
            accepted_answer_id = normalize_text(pick_first_from_row(row, QUESTION_ACCEPTED_ANSWER_CANDS))

            out[qid] = {
                "title": title,
                "body": body,
                "accepted_answer_id": accepted_answer_id,
            }

    return out


def load_answer_texts(
    answers_csv: Path,
    needed_answer_ids: Set[str],
    chunksize: int = 50000,
) -> Dict[str, str]:
    out: Dict[str, str] = {}

    for chunk in iter_csv_chunks(answers_csv, chunksize=chunksize):
        for _, row in chunk.iterrows():
            aid = normalize_text(pick_first_from_row(row, ANSWER_ID_CANDS))
            if not aid or aid not in needed_answer_ids:
                continue

            text = normalize_text(pick_first_from_row(row, ANSWER_TEXT_CANDS))
            out[aid] = text

    return out


# ----------------------------
# Build inspectable samples
# ----------------------------

def build_manual_view_record(
    obj: Dict[str, Any],
    question_meta: Dict[str, Dict[str, str]],
    answer_texts: Dict[str, str],
    answer_path_limit: int,
    question_path_limit: int,
    text_preview_len: int,
) -> Optional[Dict[str, Any]]:
    qid = get_query_id(obj)
    if not qid:
        return None

    qmeta = question_meta.get(qid)
    if not qmeta:
        return None

    selected_answer_id = normalize_text(qmeta.get("accepted_answer_id", ""))
    if not selected_answer_id:
        return None

    selected_answer_text = normalize_text(answer_texts.get(selected_answer_id, ""))
    if not selected_answer_text:
        return None

    question_text = get_query_text(obj)
    if not question_text:
        question_text = combine_title_body(qmeta.get("title", ""), qmeta.get("body", ""))
    if not question_text:
        return None

    answer_path_view: List[Dict[str, Any]] = []
    for cand in get_answer_path_candidates(obj)[:answer_path_limit]:
        cid = get_candidate_id(cand)
        if not cid:
            continue
        ctext = normalize_text(answer_texts.get(cid, ""))
        if not ctext:
            continue

        answer_path_view.append({
            "id": cid,
            "answer": shorten_text(ctext, text_preview_len),
            "rank": cand.get("rank"),
            "bm25_score": cand.get("bm25_score", cand.get("score")),
            "parent_question_id": cand.get("parent_question_id"),
            "answer_score": cand.get("answer_score"),
        })

    question_path_view: List[Dict[str, Any]] = []
    for cand in get_question_path_candidates(obj)[:question_path_limit]:
        cid = get_candidate_id(cand)
        if not cid:
            continue
        ctext = normalize_text(answer_texts.get(cid, ""))
        if not ctext:
            continue

        question_path_view.append({
            "id": cid,
            "answer": shorten_text(ctext, text_preview_len),
            "parent_question_id": cand.get("parent_question_id"),
            "selected_by": cand.get("selected_by"),
            "source_question_id": cand.get("source_question_id"),
            "source_question_rank": cand.get("source_question_rank"),
            "rank_within_source_question": cand.get("rank_within_source_question"),
            "answer_score": cand.get("answer_score"),
        })

    return {
        "id": qid,
        "question": shorten_text(question_text, text_preview_len * 2),
        "selected_answer_id": selected_answer_id,
        "selected_answer": shorten_text(selected_answer_text, text_preview_len),
        "answer_path_cand": answer_path_view,
        "question_path_cand": question_path_view,
        "num_answer_path_cand_shown": len(answer_path_view),
        "num_question_path_cand_shown": len(question_path_view),
    }


def sample_records(
    candidate_jsonl: Path,
    questions_csv: Path,
    answers_csv: Path,
    sample_size: int,
    seed: int,
    answer_path_limit: int,
    question_path_limit: int,
    text_preview_len: int,
    chunksize: int = 50000,
) -> Dict[str, Any]:
    collected = collect_needed_ids_from_candidates(candidate_jsonl)
    question_meta = load_question_meta(
        questions_csv=questions_csv,
        target_query_ids=collected["query_ids"],
        chunksize=chunksize,
    )

    selected_answer_ids = {
        normalize_text(meta.get("accepted_answer_id", ""))
        for meta in question_meta.values()
        if normalize_text(meta.get("accepted_answer_id", ""))
    }
    needed_answer_ids = set(collected["answer_ids"]) | set(selected_answer_ids)

    answer_texts = load_answer_texts(
        answers_csv=answers_csv,
        needed_answer_ids=needed_answer_ids,
        chunksize=chunksize,
    )

    eligible: List[Dict[str, Any]] = []
    for obj in iter_jsonl(candidate_jsonl):
        rec = build_manual_view_record(
            obj=obj,
            question_meta=question_meta,
            answer_texts=answer_texts,
            answer_path_limit=answer_path_limit,
            question_path_limit=question_path_limit,
            text_preview_len=text_preview_len,
        )
        if rec is not None:
            eligible.append(rec)

    rng = random.Random(seed)
    if len(eligible) <= sample_size:
        sampled = eligible
    else:
        sampled = rng.sample(eligible, sample_size)

    return {
        "eligible_count": len(eligible),
        "sampled_count": len(sampled),
        "sampled_records": sampled,
    }


# ----------------------------
# Save outputs
# ----------------------------

def save_jsonl(path: Path, records: List[Dict[str, Any]]) -> None:
    ensure_parent(path)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def render_html(records: List[Dict[str, Any]], html_path: Path) -> None:
    ensure_parent(html_path)

    parts: List[str] = []
    parts.append("""
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>BM25 Candidate Sample Review</title>
<style>
body { font-family: Arial, sans-serif; margin: 24px; line-height: 1.5; }
.card { border: 1px solid #ddd; border-radius: 10px; padding: 16px; margin-bottom: 24px; }
h1, h2, h3 { margin-top: 0; }
.block { background: #fafafa; border: 1px solid #eee; border-radius: 8px; padding: 12px; margin: 10px 0; white-space: pre-wrap; }
.meta { color: #555; font-size: 14px; margin-bottom: 8px; }
.cand { border-top: 1px dashed #ddd; margin-top: 12px; padding-top: 12px; }
.label { display: inline-block; padding: 2px 8px; border-radius: 999px; background: #eef; margin-right: 6px; font-size: 12px; }
.small { color: #666; font-size: 13px; }
</style>
</head>
<body>
<h1>BM25 Candidate Sample Review</h1>
""")

    for idx, rec in enumerate(records, start=1):
        parts.append(f'<div class="card">')
        parts.append(f"<h2>Sample {idx}</h2>")
        parts.append(f'<div class="meta"><b>Query ID:</b> {html.escape(rec["id"])}</div>')

        parts.append("<h3>Question</h3>")
        parts.append(f'<div class="block">{html.escape(rec["question"])}</div>')

        parts.append("<h3>Selected Answer</h3>")
        parts.append(
            f'<div class="meta"><b>Selected Answer ID:</b> {html.escape(rec["selected_answer_id"])}</div>'
        )
        parts.append(f'<div class="block">{html.escape(rec["selected_answer"])}</div>')

        parts.append("<h3>Answer-path Candidates</h3>")
        if rec["answer_path_cand"]:
            for cand in rec["answer_path_cand"]:
                parts.append('<div class="cand">')
                parts.append(
                    f'<div class="meta"><span class="label">answer_path</span>'
                    f'<b>ID:</b> {html.escape(str(cand.get("id", "")))} '
                    f'| <b>rank:</b> {html.escape(str(cand.get("rank", "")))} '
                    f'| <b>bm25:</b> {html.escape(str(cand.get("bm25_score", "")))} '
                    f'| <b>answer_score:</b> {html.escape(str(cand.get("answer_score", "")))}'
                    f'</div>'
                )
                parts.append(f'<div class="block">{html.escape(cand.get("answer", ""))}</div>')
                parts.append('</div>')
        else:
            parts.append('<div class="small">No answer-path candidates shown.</div>')

        parts.append("<h3>Question-path Candidates</h3>")
        if rec["question_path_cand"]:
            for cand in rec["question_path_cand"]:
                parts.append('<div class="cand">')
                parts.append(
                    f'<div class="meta"><span class="label">question_path</span>'
                    f'<b>ID:</b> {html.escape(str(cand.get("id", "")))} '
                    f'| <b>parent_question_id:</b> {html.escape(str(cand.get("parent_question_id", "")))} '
                    f'| <b>selected_by:</b> {html.escape(str(cand.get("selected_by", "")))} '
                    f'| <b>source_question_rank:</b> {html.escape(str(cand.get("source_question_rank", "")))} '
                    f'| <b>rank_within_source_question:</b> {html.escape(str(cand.get("rank_within_source_question", "")))} '
                    f'| <b>answer_score:</b> {html.escape(str(cand.get("answer_score", "")))}'
                    f'</div>'
                )
                parts.append(f'<div class="block">{html.escape(cand.get("answer", ""))}</div>')
                parts.append('</div>')
        else:
            parts.append('<div class="small">No question-path candidates shown.</div>')

        parts.append("</div>")

    parts.append("</body></html>")

    html_path.write_text("".join(parts), encoding="utf-8")


# ----------------------------
# Main
# ----------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Randomly sample BM25 candidate instances for manual inspection."
    )
    parser.add_argument("--candidate-jsonl", type=str, required=True)
    parser.add_argument("--questions-csv", type=str, required=True)
    parser.add_argument("--answers-csv", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)

    parser.add_argument("--sample-size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--answer-path-limit", type=int, default=5)
    parser.add_argument("--question-path-limit", type=int, default=5)
    parser.add_argument("--text-preview-len", type=int, default=1200)
    parser.add_argument("--chunksize", type=int, default=50000)

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    candidate_jsonl = Path(args.candidate_jsonl).resolve()
    questions_csv = Path(args.questions_csv).resolve()
    answers_csv = Path(args.answers_csv).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not candidate_jsonl.exists():
        raise FileNotFoundError(f"candidate jsonl not found: {candidate_jsonl}")
    if not questions_csv.exists():
        raise FileNotFoundError(f"questions.csv not found: {questions_csv}")
    if not answers_csv.exists():
        raise FileNotFoundError(f"answers.csv not found: {answers_csv}")

    result = sample_records(
        candidate_jsonl=candidate_jsonl,
        questions_csv=questions_csv,
        answers_csv=answers_csv,
        sample_size=args.sample_size,
        seed=args.seed,
        answer_path_limit=args.answer_path_limit,
        question_path_limit=args.question_path_limit,
        text_preview_len=args.text_preview_len,
        chunksize=args.chunksize,
    )

    sampled_records = result["sampled_records"]

    sampled_jsonl_path = out_dir / "sampled_candidates.jsonl"
    sampled_html_path = out_dir / "sampled_candidates.html"
    stats_path = out_dir / "sampled_candidates_stats.json"

    save_jsonl(sampled_jsonl_path, sampled_records)
    render_html(sampled_records, sampled_html_path)

    stats = {
        "candidate_jsonl": str(candidate_jsonl),
        "questions_csv": str(questions_csv),
        "answers_csv": str(answers_csv),
        "sample_size": args.sample_size,
        "seed": args.seed,
        "answer_path_limit": args.answer_path_limit,
        "question_path_limit": args.question_path_limit,
        "text_preview_len": args.text_preview_len,
        "eligible_count": result["eligible_count"],
        "sampled_count": result["sampled_count"],
        "outputs": {
            "sampled_jsonl": str(sampled_jsonl_path),
            "sampled_html": str(sampled_html_path),
            "stats_json": str(stats_path),
        },
    }

    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 80)
    print("Done.")
    print(f"sampled_jsonl -> {sampled_jsonl_path}")
    print(f"sampled_html  -> {sampled_html_path}")
    print(f"stats_json    -> {stats_path}")
    print("=" * 80)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()