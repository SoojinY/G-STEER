#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from jinja2 import Template

from utils import common
from utils.llm import OpenAIBackend
from utils.openai_batch import (
    DEFAULT_BATCH_COMPLETION_WINDOW,
    DEFAULT_BATCH_POLL_INTERVAL,
    build_batch_request,
    read_batch_text_results,
    sanitize_custom_id,
    submit_and_wait_batch,
    write_batch_requests,
)
from utils.paths import package_root


PROJECT_ROOT = package_root()
DEFAULT_INPUTS = [
    PROJECT_ROOT / "results/balanced/online_state/online_state_epoch1/qwen3-8B-grpo_from_sft_epoch1_balanced_online_state_epoch1.jsonl",
    PROJECT_ROOT / "results/balanced/online_state/online_state_epoch1/qwen3-8B-sft_epoch1_balanced_online_state_epoch1.jsonl",
    PROJECT_ROOT / "results/balanced/online_state/online_state_epoch2/qwen3-8B-grpo_from_sft_epoch2_balanced_online_state_epoch2.jsonl",
    PROJECT_ROOT / "results/balanced/online_state/online_state_epoch2/qwen3-8B-sft_epoch2_balanced_online_state_epoch2.jsonl",
]
DEFAULT_PROMPT = PROJECT_ROOT / "prompts/7_user_need_elicit.jinja2"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results/balanced/online_state/user_need_elicit_gpt54"
DEFAULT_MODEL = "gpt-5.4"

SYSTEM_PROMPT = (
    "You are a careful evaluation extractor for personalized query refinement. "
    "Return ONLY one valid JSON array that matches the requested schema."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract user-specific information needs from the final refined query "
            "in online-state or completed rollout JSONL files using GPT."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input",
        action="append",
        type=Path,
        default=[],
        help=(
            "Online-state JSONL input. Can be repeated. If omitted, the four "
            "balanced online-state epoch1/epoch2 files are used."
        ),
    )
    parser.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT, help="Jinja2 prompt path.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--sample-k", type=int, default=-1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--write-dry-run-requests", action="store_true")
    parser.add_argument(
        "--skip-missing-stop",
        action="store_true",
        help="Skip rollout rows that do not contain a final STOP action.",
    )
    parser.add_argument("--include-raw-output", action="store_true")

    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--max-output-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--use-chat-completions", action="store_true")
    parser.add_argument("--batch", default=True, action=argparse.BooleanOptionalAction)
    parser.add_argument(
        "--batch-completion-window",
        default=DEFAULT_BATCH_COMPLETION_WINDOW,
    )
    parser.add_argument("--batch-poll-interval", type=int, default=DEFAULT_BATCH_POLL_INTERVAL)
    parser.add_argument("--batch-job-dir", default=None)
    parser.add_argument("--batch-chunk-size", type=int, default=200)
    parser.add_argument("--max-retries", type=int, default=2)
    return parser.parse_args()


def final_stop_action(row: Dict[str, Any], *, source: Path, line_number: int) -> str:
    rollout = row.get("rollout")
    if isinstance(rollout, list):
        for step in reversed(rollout):
            if not isinstance(step, dict):
                continue
            output = step.get("output")
            if not isinstance(output, dict):
                continue
            execute = output.get("execute")
            if not isinstance(execute, dict):
                continue
            if str(execute.get("type", "")).upper() != "STOP":
                continue
            action = execute.get("action")
            if not isinstance(action, str) or not action.strip():
                raise ValueError(f"Final STOP action is empty in {source}:{line_number}")
            return action.strip()

    # Some completed rollouts expose a parsed summary directly instead of
    # wrapping it in output.execute.type=STOP.
    final_status = str(row.get("final_status", "")).strip().casefold()
    if final_status.startswith("stopped"):
        for field_name in ("downstream_input", "summary"):
            value = row.get(field_name)
            if isinstance(value, str) and value.strip():
                return value.strip()

    raise ValueError(
        f"No STOP action or completed rollout summary found in {source}:{line_number}"
    )


def output_path_for_source(output_dir: Path, source_path: Path) -> Path:
    return output_dir / f"{source_path.stem}_user_needs.jsonl"


def record_key(record: Dict[str, Any]) -> str:
    return f"{record['source_file']}:{record['line_number']}"


def load_target_records(
    input_paths: List[Path],
    output_dir: Path,
    *,
    skip_missing_stop: bool = False,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    seen_keys: Set[str] = set()
    for source_path in input_paths:
        source_path = source_path.resolve()
        if not source_path.exists():
            raise FileNotFoundError(f"Input file does not exist: {source_path}")
        output_path = output_path_for_source(output_dir, source_path)
        for line_number, row in common.read_jsonl(source_path):
            try:
                refined_query = final_stop_action(
                    row,
                    source=source_path,
                    line_number=line_number,
                )
            except ValueError as exc:
                if not skip_missing_stop:
                    raise
                print(f"Skipping row without final STOP action: {exc}")
                continue
            record = {
                "source_file": str(source_path),
                "source_stem": source_path.stem,
                "source_model_run": source_path.stem,
                "line_number": line_number,
                "instance_id": row.get("instance_id"),
                "task_id": row.get("task_id"),
                "user_id": row.get("user_id"),
                "final_status": row.get("final_status"),
                "total_steps": row.get("total_steps"),
                "refined_query": refined_query,
                "output_path": output_path,
            }
            key = record_key(record)
            if key in seen_keys:
                raise ValueError(f"Duplicate source row key: {key}")
            seen_keys.add(key)
            records.append(record)
    return records


def select_records(records: List[Dict[str, Any]], args: argparse.Namespace) -> List[Dict[str, Any]]:
    selected = list(records)
    if args.sample_k >= 0:
        selected = selected[: args.sample_k]
    return selected


def render_user_prompt(template_text: str, refined_query: str) -> str:
    return Template(template_text).render(refined_query=refined_query)


def json_array_candidates(text: str) -> Iterable[str]:
    text = text.strip()
    if not text:
        return
    yield text
    for fenced in re.findall(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE):
        yield fenced.strip()
    first_array = text.find("[")
    last_array = text.rfind("]")
    if first_array != -1 and last_array != -1 and last_array > first_array:
        yield text[first_array : last_array + 1]


def try_parse_json_array(text: str) -> Optional[List[Any]]:
    for candidate in json_array_candidates(text):
        for repaired_candidate in common.syntax_candidate_variants(candidate):
            try:
                parsed = json.loads(repaired_candidate)
            except Exception:
                continue
            if isinstance(parsed, list):
                return parsed
    return None


def normalize_evidence_span(value: Any) -> str:
    if isinstance(value, str):
        text = value.strip()
        if text:
            return text
    if isinstance(value, list):
        spans = [str(item).strip() for item in value if str(item).strip()]
        if spans:
            return "; ".join(spans)
    raise ValueError("evidence_span must be a non-empty string or list of strings.")


def normalize_need_output(parsed: List[Any]) -> List[Dict[str, str]]:
    normalized: List[Dict[str, str]] = []
    seen: Set[Tuple[str, str]] = set()
    for index, item in enumerate(parsed, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Need item {index} must be a JSON object.")
        need = item.get("need")
        if not isinstance(need, str) or not need.strip():
            raise ValueError(f"Need item {index} has an empty need.")
        evidence_span = normalize_evidence_span(item.get("evidence_span"))
        output_item = {
            "need": need.strip(),
            "evidence_span": evidence_span,
        }
        dedupe_key = (output_item["need"], output_item["evidence_span"])
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        normalized.append(output_item)
    return normalized


def output_row(
    *,
    target_record: Dict[str, Any],
    user_needs: List[Dict[str, str]],
    model: str,
    raw_output: Optional[str] = None,
) -> Dict[str, Any]:
    row = {
        "source_file": target_record["source_file"],
        "source_stem": target_record["source_stem"],
        "line_number": target_record["line_number"],
        "instance_id": target_record.get("instance_id"),
        "task_id": target_record.get("task_id"),
        "user_id": target_record.get("user_id"),
        "final_status": target_record.get("final_status"),
        "total_steps": target_record.get("total_steps"),
        "model": model,
        "refined_query": target_record["refined_query"],
        "user_needs": user_needs,
    }
    if raw_output is not None:
        row["raw_model_output"] = raw_output
    return row


def valid_existing_output_row(row: Dict[str, Any]) -> bool:
    if not isinstance(row.get("source_file"), str):
        return False
    if not isinstance(row.get("line_number"), int):
        return False
    if not isinstance(row.get("refined_query"), str) or not row["refined_query"].strip():
        return False
    user_needs = row.get("user_needs")
    if not isinstance(user_needs, list):
        return False
    try:
        normalize_need_output(user_needs)
    except Exception:
        return False
    return True


def read_existing_rows(
    *,
    all_records: List[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    valid_rows: Dict[str, Dict[str, Any]] = {}
    known_keys = {record_key(record): record for record in all_records}
    output_paths = sorted({record["output_path"] for record in all_records})
    for output_path in output_paths:
        if not output_path.exists():
            continue
        for line_number, row in common.read_jsonl(output_path):
            if not valid_existing_output_row(row):
                print(f"Existing output row is invalid and will be ignored: {output_path}:{line_number}")
                continue
            key = f"{row['source_file']}:{row['line_number']}"
            target_record = known_keys.get(key)
            if target_record is None:
                continue
            if row["refined_query"].strip() != target_record["refined_query"]:
                continue
            valid_rows[key] = row
    return valid_rows


def result_row(
    *,
    target_record: Dict[str, Any],
    valid: bool,
    skipped: bool,
    backend: str,
    model: str,
    attempt_count: int,
    error: Optional[str],
) -> Dict[str, Any]:
    return {
        "source_file": target_record["source_file"],
        "line_number": target_record["line_number"],
        "instance_id": target_record.get("instance_id"),
        "task_id": target_record.get("task_id"),
        "user_id": target_record.get("user_id"),
        "valid": valid,
        "skipped": skipped,
        "backend": backend,
        "model": model,
        "attempt_count": attempt_count,
        "error": error,
    }


def build_backend(args: argparse.Namespace) -> OpenAIBackend:
    return OpenAIBackend(
        model=args.model,
        api_key=args.api_key,
        base_url=args.base_url,
        max_output_tokens=args.max_output_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        use_chat_completions=args.use_chat_completions,
    )


def request_body_without_backend(args: argparse.Namespace, user_prompt: str) -> Dict[str, Any]:
    if args.use_chat_completions:
        body: Dict[str, Any] = {
            "model": args.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "max_completion_tokens": args.max_output_tokens,
        }
    else:
        body = {
            "model": args.model,
            "input": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "max_output_tokens": args.max_output_tokens,
        }
    if args.temperature is not None:
        body["temperature"] = args.temperature
    if args.top_p is not None:
        body["top_p"] = args.top_p
    return body


def dry_run_batch_request(
    *,
    custom_id: str,
    args: argparse.Namespace,
    user_prompt: str,
) -> Dict[str, Any]:
    return {
        "custom_id": custom_id,
        "method": "POST",
        "url": "/v1/chat/completions" if args.use_chat_completions else "/v1/responses",
        "body": request_body_without_backend(args, user_prompt),
    }


def custom_id_for_record(display_index: int, target_record: Dict[str, Any]) -> str:
    return (
        f"user-need-{display_index}-"
        f"{sanitize_custom_id(target_record['source_stem'])}-"
        f"line-{target_record['line_number']}-"
        f"instance-{sanitize_custom_id(target_record.get('instance_id'))}"
    )


def prepare_batch_records(
    *,
    target_records: List[Dict[str, Any]],
    template_text: str,
    backend: OpenAIBackend,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    total = len(target_records)
    for display_index, target_record in enumerate(target_records, start=1):
        print(
            f"[{display_index}/{total}] preparing user-need batch request "
            f"{target_record['source_stem']}:{target_record['line_number']}"
        )
        prompt = render_user_prompt(template_text, target_record["refined_query"])
        custom_id = custom_id_for_record(display_index, target_record)
        records.append(
            {
                "custom_id": custom_id,
                "target_record": target_record,
                "request": build_batch_request(
                    custom_id=custom_id,
                    backend=backend,
                    system_prompt=SYSTEM_PROMPT,
                    user_prompt=prompt,
                ),
            }
        )
    return records


def parse_batch_outputs(
    *,
    records: List[Dict[str, Any]],
    batch_results: Dict[str, Dict[str, Any]],
    args: argparse.Namespace,
    attempt: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    rows: List[Dict[str, Any]] = []
    results: List[Dict[str, Any]] = []
    failed_records: List[Dict[str, Any]] = []
    for record in records:
        target_record = record["target_record"]
        try:
            batch_result = batch_results.get(record["custom_id"])
            if batch_result is None:
                raise ValueError("No user-need batch result found for custom_id.")
            if not batch_result.get("ok"):
                raise ValueError(str(batch_result.get("error")))

            raw_output = str(batch_result["text"])
            parsed = try_parse_json_array(raw_output)
            if parsed is None:
                raise ValueError("Model output is not a valid JSON array.")
            rows.append(
                output_row(
                    target_record=target_record,
                    user_needs=normalize_need_output(parsed),
                    model=args.model,
                    raw_output=raw_output if args.include_raw_output else None,
                )
            )
            results.append(
                result_row(
                    target_record=target_record,
                    valid=True,
                    skipped=False,
                    backend="gpt",
                    model=args.model,
                    attempt_count=attempt,
                    error=None,
                )
            )
        except Exception as exc:
            failed_record = dict(record)
            failed_record["last_error"] = str(exc)
            failed_records.append(failed_record)
            print(
                "  user-need batch result failed for "
                f"{target_record['source_stem']}:{target_record['line_number']}: "
                f"{common.clip(str(exc), 240)}"
            )
    return rows, results, failed_records


def fixed_chunk_records(
    records: List[Dict[str, Any]],
    chunk_size: int,
) -> List[Tuple[Optional[int], List[Dict[str, Any]]]]:
    if chunk_size <= 0 or chunk_size >= len(records):
        return [(None, records)]
    chunks: List[Tuple[Optional[int], List[Dict[str, Any]]]] = []
    for chunk_index, start in enumerate(range(0, len(records), chunk_size), start=1):
        chunks.append((chunk_index, records[start : start + chunk_size]))
    return chunks


def batch_artifact_dir(args: argparse.Namespace, output_dir: Path) -> Path:
    if args.batch_job_dir:
        return Path(args.batch_job_dir)
    return output_dir / "_batch_user_need_elicit_gpt" / time.strftime("%Y%m%d-%H%M%S")


def extract_user_needs_gpt_batch(
    *,
    target_records: List[Dict[str, Any]],
    template_text: str,
    output_dir: Path,
    backend: OpenAIBackend,
    args: argparse.Namespace,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    batch_dir = batch_artifact_dir(args, output_dir)
    batch_dir.mkdir(parents=True, exist_ok=True)
    print(f"Using OpenAI Batch API artifacts under: {batch_dir}")

    records = prepare_batch_records(
        target_records=target_records,
        template_text=template_text,
        backend=backend,
    )
    if not records:
        return [], []

    rows: List[Dict[str, Any]] = []
    results: List[Dict[str, Any]] = []
    remaining_records = records
    max_attempts = max(0, args.max_retries) + 1

    for attempt in range(1, max_attempts + 1):
        print(
            f"Submitting user-need batch attempt {attempt}/{max_attempts} "
            f"with {len(remaining_records)} requests."
        )
        next_remaining_records: List[Dict[str, Any]] = []
        chunks = fixed_chunk_records(remaining_records, args.batch_chunk_size)
        total_chunks = len(chunks)
        for chunk_index, chunk in chunks:
            suffix = f"attempt{attempt:02d}"
            if chunk_index is not None:
                suffix = f"{suffix}_part{chunk_index:03d}"
                print(
                    f"Submitting user-need batch chunk {chunk_index}/{total_chunks} "
                    f"with {len(chunk)} requests."
                )

            input_path = batch_dir / f"user_need_requests_{suffix}.jsonl"
            output_path = batch_dir / f"user_need_output_{suffix}.jsonl"
            error_path = batch_dir / f"user_need_errors_{suffix}.jsonl"
            for path in (output_path, error_path):
                if path.exists():
                    path.unlink()
            write_batch_requests(input_path, [record["request"] for record in chunk])

            try:
                submit_and_wait_batch(
                    backend=backend,
                    input_path=input_path,
                    stage=f"user_need_{suffix}",
                    completion_window=args.batch_completion_window,
                    poll_interval=args.batch_poll_interval,
                    output_path=output_path,
                    error_path=error_path,
                )
                batch_results = read_batch_text_results(
                    paths=[output_path, error_path],
                    backend=backend,
                )
                if not batch_results:
                    raise RuntimeError(
                        "No user-need batch results were loaded from "
                        f"{output_path} or {error_path}."
                    )
                chunk_rows, chunk_results, failed_records = parse_batch_outputs(
                    records=chunk,
                    batch_results=batch_results,
                    args=args,
                    attempt=attempt,
                )
                rows.extend(chunk_rows)
                results.extend(chunk_results)
                next_remaining_records.extend(failed_records)
            except Exception as exc:
                print(f"  user-need batch chunk failed: {common.clip(str(exc), 240)}")
                for record in chunk:
                    failed_record = dict(record)
                    failed_record["last_error"] = str(exc)
                    next_remaining_records.append(failed_record)

        remaining_records = next_remaining_records
        if not remaining_records:
            break

    if remaining_records:
        for record in remaining_records:
            results.append(
                result_row(
                    target_record=record["target_record"],
                    valid=False,
                    skipped=False,
                    backend="gpt",
                    model=args.model,
                    attempt_count=max_attempts,
                    error=record.get("last_error", "User-need batch request failed."),
                )
            )
    return rows, results


def extract_user_needs_gpt_direct(
    *,
    target_records: List[Dict[str, Any]],
    template_text: str,
    backend: OpenAIBackend,
    args: argparse.Namespace,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rows: List[Dict[str, Any]] = []
    results: List[Dict[str, Any]] = []
    max_attempts = max(0, args.max_retries) + 1
    total = len(target_records)
    for display_index, target_record in enumerate(target_records, start=1):
        print(
            f"[{display_index}/{total}] extracting user needs for "
            f"{target_record['source_stem']}:{target_record['line_number']}"
        )
        prompt = render_user_prompt(template_text, target_record["refined_query"])
        last_error: Optional[str] = None
        for attempt in range(1, max_attempts + 1):
            try:
                raw_output = backend.generate(SYSTEM_PROMPT, prompt)
                parsed = try_parse_json_array(raw_output)
                if parsed is None:
                    raise ValueError("Model output is not a valid JSON array.")
                rows.append(
                    output_row(
                        target_record=target_record,
                        user_needs=normalize_need_output(parsed),
                        model=args.model,
                        raw_output=raw_output if args.include_raw_output else None,
                    )
                )
                results.append(
                    result_row(
                        target_record=target_record,
                        valid=True,
                        skipped=False,
                        backend="gpt",
                        model=args.model,
                        attempt_count=attempt,
                        error=None,
                    )
                )
                break
            except Exception as exc:
                last_error = str(exc)
                print(
                    f"  attempt {attempt}/{max_attempts} failed for "
                    f"{target_record['source_stem']}:{target_record['line_number']}: "
                    f"{common.clip(last_error, 240)}"
                )
        else:
            results.append(
                result_row(
                    target_record=target_record,
                    valid=False,
                    skipped=False,
                    backend="gpt",
                    model=args.model,
                    attempt_count=max_attempts,
                    error=last_error,
                )
            )
    return rows, results


def write_dry_run_requests(
    *,
    target_records: List[Dict[str, Any]],
    template_text: str,
    output_dir: Path,
    args: argparse.Namespace,
) -> Path:
    batch_dir = batch_artifact_dir(args, output_dir)
    batch_dir.mkdir(parents=True, exist_ok=True)
    requests: List[Dict[str, Any]] = []
    for display_index, target_record in enumerate(target_records, start=1):
        prompt = render_user_prompt(template_text, target_record["refined_query"])
        requests.append(
            dry_run_batch_request(
                custom_id=custom_id_for_record(display_index, target_record),
                args=args,
                user_prompt=prompt,
            )
        )
    request_path = batch_dir / "user_need_requests_dry_run.jsonl"
    write_batch_requests(request_path, requests)
    return request_path


def write_output_rows(
    *,
    output_dir: Path,
    all_records: List[Dict[str, Any]],
    rows_by_key: Dict[str, Dict[str, Any]],
) -> None:
    records_by_output_path: Dict[Path, List[Dict[str, Any]]] = {}
    for record in all_records:
        key = record_key(record)
        if key not in rows_by_key:
            continue
        records_by_output_path.setdefault(record["output_path"], []).append(rows_by_key[key])

    for output_path, rows in records_by_output_path.items():
        output_path.parent.mkdir(parents=True, exist_ok=True)
        common.write_jsonl(output_path, rows)
        print(f"Wrote {len(rows)} rows to: {output_path}")


def input_paths_from_args(args: argparse.Namespace) -> List[Path]:
    values = args.input or DEFAULT_INPUTS
    return [Path(value) for value in values]


def main() -> None:
    args = parse_args()
    input_paths = input_paths_from_args(args)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    template_text = common.read_text(args.prompt)
    if "refined_query" not in template_text:
        raise ValueError("Prompt must include the Jinja2 variable refined_query.")

    all_records = load_target_records(
        input_paths,
        output_dir,
        skip_missing_stop=args.skip_missing_stop,
    )
    selected_records = select_records(all_records, args)
    selected_keys = {record_key(record) for record in selected_records}
    print(
        f"Loaded {len(all_records)} rollout rows from {len(input_paths)} input files; "
        f"selected {len(selected_records)} rows."
    )
    if selected_records:
        first = selected_records[0]
        print(
            f"First selected refined query: {first['source_stem']}:{first['line_number']} "
            f"instance_id={first.get('instance_id')!r}."
        )

    if args.dry_run:
        print(
            f"Dry run complete: selected {len(selected_records)} user-need requests "
            f"using model={args.model}."
        )
        if args.write_dry_run_requests:
            request_path = write_dry_run_requests(
                target_records=selected_records,
                template_text=template_text,
                output_dir=output_dir,
                args=args,
            )
            print(f"Wrote dry-run batch request JSONL: {request_path}")
        return

    existing_rows = read_existing_rows(all_records=all_records)
    results: List[Dict[str, Any]] = []
    if not args.overwrite:
        for target_record in selected_records:
            key = record_key(target_record)
            if key in existing_rows:
                results.append(
                    result_row(
                        target_record=target_record,
                        valid=True,
                        skipped=True,
                        backend="gpt",
                        model=args.model,
                        attempt_count=0,
                        error=None,
                    )
                )
                print(
                    "Skipping existing valid user-need row: "
                    f"{target_record['source_stem']}:{target_record['line_number']}"
                )

    pending_records = [
        record
        for record in selected_records
        if args.overwrite or record_key(record) not in existing_rows
    ]

    generated_rows: List[Dict[str, Any]] = []
    if pending_records:
        backend = build_backend(args)
        if args.batch:
            generated_rows, generated_results = extract_user_needs_gpt_batch(
                target_records=pending_records,
                template_text=template_text,
                output_dir=output_dir,
                backend=backend,
                args=args,
            )
        else:
            generated_rows, generated_results = extract_user_needs_gpt_direct(
                target_records=pending_records,
                template_text=template_text,
                backend=backend,
                args=args,
            )
        results.extend(generated_results)

    rows_by_key = dict(existing_rows)
    if args.overwrite:
        rows_by_key = {
            key: row
            for key, row in rows_by_key.items()
            if key not in selected_keys
        }
    for row in generated_rows:
        key = f"{row['source_file']}:{row['line_number']}"
        rows_by_key[key] = row

    write_output_rows(
        output_dir=output_dir,
        all_records=all_records,
        rows_by_key=rows_by_key,
    )

    summary_path = output_dir / "_user_need_elicit_results.jsonl"
    common.write_jsonl(summary_path, results)
    print(f"Done. User-need extraction outputs saved under: {output_dir}")
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
