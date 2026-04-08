from __future__ import annotations

import argparse
import csv
import html
import json
import math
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


def shorten_text(text: str, max_len: int = 3000) -> str:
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
    # judge-ready JSONL이면 question이 바로 있을 수 있음
    q = pick_first_from_dict(obj, ["question"])
    if normalize_text(q):
        return normalize_text(q)

    title = pick_first_from_dict(obj, ["query_title", "title", "Title"])
    body = pick_first_from_dict(obj, ["query_body", "query", "text", "Body", "body"])
    return combine_title_body(title, body)


def get_selected_answer_id(obj: Dict[str, Any]) -> str:
    return normalize_text(pick_first_from_dict(obj, ["selected_answer_id", "AcceptedAnswerId", "accepted_answer_id"]))


def get_selected_answer_text(obj: Dict[str, Any]) -> str:
    return normalize_text(pick_first_from_dict(obj, ["selected_answer"]))


def get_answer_path_candidates(obj: Dict[str, Any]) -> List[Dict[str, Any]]:
    value = pick_first_from_dict(obj, ["answer_path_cand", "answer_path"])
    return value if isinstance(value, list) else []


def get_question_path_candidates(obj: Dict[str, Any]) -> List[Dict[str, Any]]:
    value = pick_first_from_dict(obj, ["question_path_cand", "question_path_answers", "question_path"])
    return value if isinstance(value, list) else []


def get_candidate_id(cand: Dict[str, Any]) -> str:
    return normalize_text(pick_first_from_dict(cand, ["id", "Id"]))


def get_candidate_answer_text(cand: Dict[str, Any]) -> str:
    return normalize_text(pick_first_from_dict(cand, ["answer", "text", "candidate_text"]))


# ----------------------------
# Input IDs
# ----------------------------

def load_target_ids(ids_arg: Optional[str], ids_file: Optional[Path]) -> List[str]:
    ids: List[str] = []

    if ids_arg:
        ids.extend([normalize_text(x) for x in ids_arg.split(",") if normalize_text(x)])

    if ids_file:
        with ids_file.open("r", encoding="utf-8") as f:
            for line in f:
                qid = normalize_text(line)
                if qid:
                    ids.append(qid)

    # unique preserving order
    seen = set()
    out = []
    for qid in ids:
        if qid not in seen:
            out.append(qid)
            seen.add(qid)
    return out


# ----------------------------
# Load metadata/texts
# ----------------------------

def collect_needed_answer_ids(
    matched_objects: List[Dict[str, Any]],
    question_meta: Dict[str, Dict[str, str]],
) -> Set[str]:
    needed: Set[str] = set()

    for obj in matched_objects:
        qid = get_query_id(obj)
        qmeta = question_meta.get(qid, {})
        selected_answer_id = normalize_text(qmeta.get("accepted_answer_id", "")) or get_selected_answer_id(obj)
        if selected_answer_id:
            needed.add(selected_answer_id)

        for cand in get_answer_path_candidates(obj):
            cid = get_candidate_id(cand)
            if cid and not get_candidate_answer_text(cand):
                needed.add(cid)

        for cand in get_question_path_candidates(obj):
            cid = get_candidate_id(cand)
            if cid and not get_candidate_answer_text(cand):
                needed.add(cid)

    return needed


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

            out[qid] = {
                "title": normalize_text(pick_first_from_row(row, QUESTION_TITLE_CANDS)),
                "body": normalize_text(pick_first_from_row(row, QUESTION_BODY_CANDS)),
                "accepted_answer_id": normalize_text(pick_first_from_row(row, QUESTION_ACCEPTED_ANSWER_CANDS)),
            }

    return out


def load_answer_texts(
    answers_csv: Path,
    needed_answer_ids: Set[str],
    chunksize: int = 50000,
) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not needed_answer_ids:
        return out

    for chunk in iter_csv_chunks(answers_csv, chunksize=chunksize):
        for _, row in chunk.iterrows():
            aid = normalize_text(pick_first_from_row(row, ANSWER_ID_CANDS))
            if not aid or aid not in needed_answer_ids:
                continue

            out[aid] = normalize_text(pick_first_from_row(row, ANSWER_TEXT_CANDS))

    return out


# ----------------------------
# Build output records
# ----------------------------

def enrich_answer_path(
    obj: Dict[str, Any],
    answer_texts: Dict[str, str],
    max_cands: int,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []

    for cand in get_answer_path_candidates(obj)[:max_cands]:
        cid = get_candidate_id(cand)
        if not cid:
            continue

        answer_text = get_candidate_answer_text(cand)
        if not answer_text:
            answer_text = normalize_text(answer_texts.get(cid, ""))

        out.append({
            "id": cid,
            "answer": answer_text,
            "rank": cand.get("rank"),
            "bm25_score": cand.get("bm25_score", cand.get("score")),
            "parent_question_id": cand.get("parent_question_id"),
            "answer_score": cand.get("answer_score"),
        })

    return out


def enrich_question_path(
    obj: Dict[str, Any],
    answer_texts: Dict[str, str],
    max_cands: int,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []

    for cand in get_question_path_candidates(obj)[:max_cands]:
        cid = get_candidate_id(cand)
        if not cid:
            continue

        answer_text = get_candidate_answer_text(cand)
        if not answer_text:
            answer_text = normalize_text(answer_texts.get(cid, ""))

        out.append({
            "id": cid,
            "answer": answer_text,
            "parent_question_id": normalize_text(
                pick_first_from_dict(cand, ["parent_question_id", "ParentId", "ParentID"])
            ),
            "selected_by": normalize_text(pick_first_from_dict(cand, ["selected_by"])),
            "source_question_id": normalize_text(pick_first_from_dict(cand, ["source_question_id"])),
            "source_question_rank": cand.get("source_question_rank"),
            "rank_within_source_question": cand.get("rank_within_source_question"),
            "bm25_score": cand.get("bm25_score", cand.get("score")),
            "answer_score": cand.get("answer_score"),
        })

    return out


def build_view_records(
    matched_objects: List[Dict[str, Any]],
    question_meta: Dict[str, Dict[str, str]],
    answer_texts: Dict[str, str],
    target_ids_in_order: List[str],
    max_answer_path: int,
    max_question_path: int,
) -> List[Dict[str, Any]]:
    obj_map = {get_query_id(obj): obj for obj in matched_objects}
    records: List[Dict[str, Any]] = []

    for qid in target_ids_in_order:
        obj = obj_map.get(qid)
        if not obj:
            continue

        qmeta = question_meta.get(qid, {})
        question = get_query_text(obj)
        if not question:
            question = combine_title_body(qmeta.get("title", ""), qmeta.get("body", ""))

        selected_answer_id = normalize_text(qmeta.get("accepted_answer_id", "")) or get_selected_answer_id(obj)
        selected_answer = get_selected_answer_text(obj)
        if not selected_answer and selected_answer_id:
            selected_answer = normalize_text(answer_texts.get(selected_answer_id, ""))

        records.append({
            "id": qid,
            "question": question,
            "selected_answer_id": selected_answer_id,
            "selected_answer": selected_answer,
            "answer_path_cand": enrich_answer_path(obj, answer_texts, max_answer_path),
            "question_path_cand": enrich_question_path(obj, answer_texts, max_question_path),
        })

    return records


# ----------------------------
# HTML rendering
# ----------------------------

def render_html(records: List[Dict[str, Any]], html_path: Path, preview_len: int) -> None:
    ensure_parent(html_path)

    parts: List[str] = []
    parts.append("""
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Candidate Viewer</title>
<style>
body { font-family: Arial, sans-serif; margin: 24px; line-height: 1.55; }
.card { border: 1px solid #ddd; border-radius: 10px; padding: 18px; margin-bottom: 28px; }
.block { background: #fafafa; border: 1px solid #eee; border-radius: 8px; padding: 12px; margin: 10px 0; white-space: pre-wrap; }
.meta { color: #555; font-size: 14px; margin-bottom: 8px; }
.cand { border-top: 1px dashed #ddd; margin-top: 12px; padding-top: 12px; }
.label { display: inline-block; padding: 2px 8px; border-radius: 999px; background: #eef; margin-right: 6px; font-size: 12px; }
.small { color: #666; font-size: 13px; }
</style>
</head>
<body>
<h1>Candidate Viewer</h1>
""")

    for idx, rec in enumerate(records, start=1):
        parts.append('<div class="card">')
        parts.append(f"<h2>Sample {idx}</h2>")
        parts.append(f'<div class="meta"><b>Query ID:</b> {html.escape(rec["id"])}</div>')

        parts.append("<h3>Question</h3>")
        parts.append(f'<div class="block">{html.escape(shorten_text(rec["question"], preview_len * 2))}</div>')

        parts.append("<h3>Selected Answer</h3>")
        parts.append(f'<div class="meta"><b>Selected Answer ID:</b> {html.escape(rec["selected_answer_id"])}</div>')
        parts.append(f'<div class="block">{html.escape(shorten_text(rec["selected_answer"], preview_len))}</div>')

        parts.append("<h3>Answer-path Candidates</h3>")
        if rec["answer_path_cand"]:
            for cand in rec["answer_path_cand"]:
                parts.append('<div class="cand">')
                parts.append(
                    f'<div class="meta"><span class="label">answer_path_cand</span>'
                    f'<b>ID:</b> {html.escape(str(cand.get("id", "")))} '
                    f'| <b>rank:</b> {html.escape(str(cand.get("rank", "")))} '
                    f'| <b>bm25:</b> {html.escape(str(cand.get("bm25_score", "")))} '
                    f'| <b>answer_score:</b> {html.escape(str(cand.get("answer_score", "")))}'
                    f'</div>'
                )
                parts.append(f'<div class="block">{html.escape(shorten_text(cand.get("answer", ""), preview_len))}</div>')
                parts.append('</div>')
        else:
            parts.append('<div class="small">No answer-path candidates.</div>')

        parts.append("<h3>Question-path Candidates</h3>")
        if rec["question_path_cand"]:
            for cand in rec["question_path_cand"]:
                parts.append('<div class="cand">')
                parts.append(
                    f'<div class="meta"><span class="label">question_path_cand</span>'
                    f'<b>ID:</b> {html.escape(str(cand.get("id", "")))} '
                    f'| <b>parent_question_id:</b> {html.escape(str(cand.get("parent_question_id", "")))} '
                    f'| <b>selected_by:</b> {html.escape(str(cand.get("selected_by", "")))} '
                    f'| <b>source_question_rank:</b> {html.escape(str(cand.get("source_question_rank", "")))} '
                    f'| <b>rank_within_source_question:</b> {html.escape(str(cand.get("rank_within_source_question", "")))} '
                    f'| <b>answer_score:</b> {html.escape(str(cand.get("answer_score", "")))}'
                    f'</div>'
                )
                parts.append(f'<div class="block">{html.escape(shorten_text(cand.get("answer", ""), preview_len))}</div>')
                parts.append('</div>')
        else:
            parts.append('<div class="small">No question-path candidates.</div>')

        parts.append("</div>")

    parts.append("</body></html>")
    html_path.write_text("".join(parts), encoding="utf-8")


# ----------------------------
# Main
# ----------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="View selected candidate instances by query IDs.")
    parser.add_argument("--input-jsonl", type=str, required=True, help="Candidate JSONL or judge-ready JSONL")
    parser.add_argument("--questions-csv", type=str, required=True, help="Path to questions.csv")
    parser.add_argument("--answers-csv", type=str, required=True, help="Path to answers.csv")

    parser.add_argument("--ids", type=str, default=None, help="Comma-separated query IDs")
    parser.add_argument("--ids-file", type=str, default=None, help="Path to text file with one query ID per line")

    parser.add_argument("--out-html", type=str, required=True, help="Output HTML path")
    parser.add_argument("--out-jsonl", type=str, default=None, help="Optional output JSONL path")
    parser.add_argument("--max-answer-path", type=int, default=10)
    parser.add_argument("--max-question-path", type=int, default=10)
    parser.add_argument("--preview-len", type=int, default=3000)
    parser.add_argument("--chunksize", type=int, default=50000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    input_jsonl = Path(args.input_jsonl).resolve()
    questions_csv = Path(args.questions_csv).resolve()
    answers_csv = Path(args.answers_csv).resolve()
    out_html = Path(args.out_html).resolve()
    out_jsonl = Path(args.out_jsonl).resolve() if args.out_jsonl else None
    ids_file = Path(args.ids_file).resolve() if args.ids_file else None

    if not input_jsonl.exists():
        raise FileNotFoundError(f"input jsonl not found: {input_jsonl}")
    if not questions_csv.exists():
        raise FileNotFoundError(f"questions.csv not found: {questions_csv}")
    if not answers_csv.exists():
        raise FileNotFoundError(f"answers.csv not found: {answers_csv}")
    if ids_file and not ids_file.exists():
        raise FileNotFoundError(f"ids file not found: {ids_file}")

    target_ids = load_target_ids(args.ids, ids_file)
    if not target_ids:
        raise ValueError("No target IDs provided. Use --ids or --ids-file.")

    target_id_set = set(target_ids)

    matched_objects: List[Dict[str, Any]] = []
    for obj in iter_jsonl(input_jsonl):
        qid = get_query_id(obj)
        if qid in target_id_set:
            matched_objects.append(obj)

    question_meta = load_question_meta(
        questions_csv=questions_csv,
        target_query_ids=target_id_set,
        chunksize=args.chunksize,
    )

    needed_answer_ids = collect_needed_answer_ids(matched_objects, question_meta)
    answer_texts = load_answer_texts(
        answers_csv=answers_csv,
        needed_answer_ids=needed_answer_ids,
        chunksize=args.chunksize,
    )

    records = build_view_records(
        matched_objects=matched_objects,
        question_meta=question_meta,
        answer_texts=answer_texts,
        target_ids_in_order=target_ids,
        max_answer_path=args.max_answer_path,
        max_question_path=args.max_question_path,
    )

    render_html(records, out_html, preview_len=args.preview_len)

    if out_jsonl:
        ensure_parent(out_jsonl)
        with out_jsonl.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print("=" * 80)
    print("Done.")
    print(f"matched_ids   -> {len(records)} / {len(target_ids)}")
    print(f"output_html   -> {out_html}")
    if out_jsonl:
        print(f"output_jsonl  -> {out_jsonl}")
    print("=" * 80)


if __name__ == "__main__":
    main()