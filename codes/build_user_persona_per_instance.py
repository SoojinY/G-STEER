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
DEFAULT_TARGET_DIR = PROJECT_ROOT / "data/elicitation_targets_valid"
DEFAULT_PROMPT = PROJECT_ROOT / "prompts/5_1_user_persona_per_instance.jinja2"
DEFAULT_OUTPUT_FILE = PROJECT_ROOT / "data/user_persona_per_instance.jsonl"
DEFAULT_MODEL = "gpt-5.4"

SYSTEM_PROMPT = (
    "You are a careful task-relevant persona extraction assistant. "
    "Return ONLY one valid JSON object that matches the requested schema."
)
MODEL_OUTPUT_FIELDS = {"relevant_facts", "persona_summary"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build task-relevant persona cards for each target instance.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--target-dir", type=Path, default=DEFAULT_TARGET_DIR)
    parser.add_argument("--persona-file", type=Path, required=True)
    parser.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT)
    parser.add_argument("--output-file", type=Path, default=DEFAULT_OUTPUT_FILE)
    parser.add_argument("--sample-k", type=int, default=-1)
    parser.add_argument("--user-id", action="append", default=[])
    parser.add_argument("--user-ids", default="")
    parser.add_argument("--instance-id", action="append", default=[])
    parser.add_argument("--instance-ids", default="")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--write-dry-run-requests", action="store_true")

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
    parser.add_argument("--batch-chunk-size", type=int, default=50)
    parser.add_argument("--max-retries", type=int, default=10)
    return parser.parse_args()


def instance_sort_key(item: Dict[str, Any]) -> Tuple[Tuple[int, Any], Tuple[int, Any]]:
    return (common.user_sort_key(str(item["user_id"])), common.value_sort_key(item["instance_id"]))


def instance_key(item: Dict[str, Any]) -> str:
    return str(item["instance_id"])


def strip_user_id_keys(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: strip_user_id_keys(item)
            for key, item in value.items()
            if key not in {"userid", "user_id"}
        }
    if isinstance(value, list):
        return [strip_user_id_keys(item) for item in value]
    return value


def load_personas(persona_file: Path) -> Dict[str, Dict[str, Any]]:
    personas: Dict[str, Dict[str, Any]] = {}
    for row in common.read_jsonl_rows(persona_file):
        user_id = row.get("userid")
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError(f"Persona row is missing non-empty userid: {persona_file}")
        user_id = user_id.strip()
        if user_id in personas:
            raise ValueError(f"Duplicate persona userid in {persona_file}: {user_id}")
        personas[user_id] = row
    return personas


def load_target_inputs(target_dir: Path, personas: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    target_inputs: List[Dict[str, Any]] = []
    seen_instances: Set[str] = set()
    for path in common.list_input_paths(target_dir):
        payload = common.read_json(path)
        instance_id = payload.get("instance_id", path.stem)
        instance_id_key = str(instance_id)
        if instance_id_key in seen_instances:
            raise ValueError(f"Duplicate target instance_id: {instance_id_key}")
        seen_instances.add(instance_id_key)

        user_id = payload.get("user_id")
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError(f"Target {path} is missing non-empty user_id.")
        user_id = user_id.strip()
        if user_id not in personas:
            raise ValueError(
                f"Target {path} has user_id={user_id}, but no matching persona userid exists."
            )

        task = payload.get("task")
        if not isinstance(task, str) or not task.strip():
            raise ValueError(f"Target {path} is missing non-empty task.")

        target_inputs.append(
            {
                "instance_id": instance_id,
                "user_id": user_id,
                "task_id": payload.get("task_id"),
                "domain": payload.get("domain"),
                "task": task.strip(),
                "persona": personas[user_id],
            }
        )
    return sorted(target_inputs, key=instance_sort_key)


def selected_target_inputs(
    target_inputs: List[Dict[str, Any]],
    args: argparse.Namespace,
) -> List[Dict[str, Any]]:
    requested_users = common.requested_values(args.user_ids, repeated_values=args.user_id)
    requested_instances = common.requested_values(args.instance_ids, repeated_values=args.instance_id)
    selected = [
        item
        for item in target_inputs
        if (not requested_users or item["user_id"] in requested_users)
        and (not requested_instances or str(item["instance_id"]) in requested_instances)
    ]
    selected = sorted(selected, key=instance_sort_key)
    if args.sample_k >= 0:
        selected = selected[: args.sample_k]
    return selected


def render_user_prompt(template_text: str, target_input: Dict[str, Any]) -> str:
    persona_without_user_id = strip_user_id_keys(target_input["persona"])
    return Template(template_text).render(
        task=target_input["task"],
        full_persona=json.dumps(persona_without_user_id, ensure_ascii=False, indent=2),
    )


def json_object_candidates(text: str) -> Iterable[str]:
    text = text.strip()
    if not text:
        return
    yield text
    for fenced in re.findall(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE):
        yield fenced.strip()
    first_object = text.find("{")
    last_object = text.rfind("}")
    if first_object != -1 and last_object != -1 and last_object > first_object:
        yield text[first_object : last_object + 1]


def try_parse_json_object(text: str) -> Optional[Dict[str, Any]]:
    for candidate in json_object_candidates(text):
        for repaired_candidate in common.syntax_candidate_variants(candidate):
            try:
                parsed = json.loads(repaired_candidate)
            except Exception:
                continue
            if isinstance(parsed, dict):
                return parsed
    return None


def normalize_persona_output(
    *,
    target_input: Dict[str, Any],
    parsed: Dict[str, Any],
) -> Dict[str, Any]:
    parsed_fields = set(parsed.keys())
    if parsed_fields != MODEL_OUTPUT_FIELDS:
        missing = sorted(MODEL_OUTPUT_FIELDS - parsed_fields)
        extra = sorted(parsed_fields - MODEL_OUTPUT_FIELDS)
        raise ValueError(
            "Model output must contain exactly relevant_facts and persona_summary; "
            f"missing={missing}, extra={extra}"
        )

    relevant_facts = parsed["relevant_facts"]
    if not isinstance(relevant_facts, list):
        raise ValueError("relevant_facts must be a list.")
    normalized_facts: List[str] = []
    seen_facts: Set[str] = set()
    for fact in relevant_facts:
        if not isinstance(fact, str) or not fact.strip():
            raise ValueError("relevant_facts must contain non-empty strings only.")
        fact_text = fact.strip()
        if fact_text in seen_facts:
            continue
        seen_facts.add(fact_text)
        normalized_facts.append(fact_text)

    persona_summary = parsed["persona_summary"]
    if not isinstance(persona_summary, str) or not persona_summary.strip():
        raise ValueError("persona_summary must be a non-empty string.")

    return {
        "instance_id": target_input["instance_id"],
        "user_id": target_input["user_id"],
        "task_id": target_input.get("task_id"),
        "domain": target_input.get("domain"),
        "relevant_facts": normalized_facts,
        "persona_summary": persona_summary.strip(),
    }


def read_valid_existing_rows(
    output_file: Path,
    target_inputs_by_key: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    if not output_file.exists():
        return {}

    valid_rows: Dict[str, Dict[str, Any]] = {}
    for row in common.read_jsonl_rows(output_file):
        instance_id = row.get("instance_id")
        if instance_id is None:
            continue
        key = str(instance_id)
        target_input = target_inputs_by_key.get(key)
        if target_input is None:
            continue
        if row.get("user_id") != target_input["user_id"]:
            continue
        parsed = {
            "relevant_facts": row.get("relevant_facts"),
            "persona_summary": row.get("persona_summary"),
        }
        try:
            valid_rows[key] = normalize_persona_output(
                target_input=target_input,
                parsed=parsed,
            )
        except Exception as exc:
            print(f"Existing row for instance_id={key} is invalid: {exc}")
    return valid_rows


def result_row(
    *,
    target_input: Dict[str, Any],
    valid: bool,
    skipped: bool,
    backend: str,
    model: str,
    attempt_count: int,
    error: Optional[str],
) -> Dict[str, Any]:
    return {
        "instance_id": target_input["instance_id"],
        "user_id": target_input["user_id"],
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


def custom_id_for_target(display_index: int, target_input: Dict[str, Any]) -> str:
    return (
        f"user-persona-{display_index}-"
        f"{sanitize_custom_id(target_input['user_id'])}-"
        f"instance-{sanitize_custom_id(target_input['instance_id'])}"
    )


def prepare_batch_records(
    *,
    target_inputs: List[Dict[str, Any]],
    template_text: str,
    backend: OpenAIBackend,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    total = len(target_inputs)
    for display_index, target_input in enumerate(target_inputs, start=1):
        print(
            f"[{display_index}/{total}] preparing persona batch request "
            f"{target_input['user_id']}/{target_input['instance_id']}"
        )
        prompt = render_user_prompt(template_text, target_input)
        custom_id = custom_id_for_target(display_index, target_input)
        records.append(
            {
                "custom_id": custom_id,
                "target_input": target_input,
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
        target_input = record["target_input"]
        instance_id = target_input["instance_id"]
        try:
            batch_result = batch_results.get(record["custom_id"])
            if batch_result is None:
                raise ValueError("No persona batch result found for custom_id.")
            if not batch_result.get("ok"):
                raise ValueError(str(batch_result.get("error")))

            parsed = try_parse_json_object(str(batch_result["text"]))
            if parsed is None:
                raise ValueError("Model output is not a valid JSON object.")
            rows.append(normalize_persona_output(target_input=target_input, parsed=parsed))
            results.append(
                result_row(
                    target_input=target_input,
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
                f"  persona batch result failed for instance_id={instance_id}: "
                f"{common.clip(str(exc), 240)}"
            )
    return rows, results, failed_records


def chunk_records(
    records: List[Dict[str, Any]],
    chunk_size: int,
) -> List[Tuple[Optional[int], List[Dict[str, Any]]]]:
    if chunk_size <= 0 or chunk_size >= len(records):
        return [(None, records)]
    return [
        (chunk_index, records[start : start + chunk_size])
        for chunk_index, start in enumerate(range(0, len(records), chunk_size), start=1)
    ]


def batch_artifact_dir(args: argparse.Namespace, output_file: Path) -> Path:
    if args.batch_job_dir:
        return Path(args.batch_job_dir)
    return output_file.parent / "_batch_user_persona_per_instance_gpt" / time.strftime(
        "%Y%m%d-%H%M%S"
    )


def build_personas_gpt_batch(
    *,
    target_inputs: List[Dict[str, Any]],
    template_text: str,
    output_file: Path,
    backend: OpenAIBackend,
    args: argparse.Namespace,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    batch_dir = batch_artifact_dir(args, output_file)
    batch_dir.mkdir(parents=True, exist_ok=True)
    print(f"Using OpenAI Batch API artifacts under: {batch_dir}")

    records = prepare_batch_records(
        target_inputs=target_inputs,
        template_text=template_text,
        backend=backend,
    )
    if not records:
        return [], []

    rows: List[Dict[str, Any]] = []
    results: List[Dict[str, Any]] = []
    remaining_records = records
    max_retries = max(0, args.max_retries)
    max_attempts = max_retries + 1

    for attempt in range(1, max_attempts + 1):
        print(
            f"Submitting persona batch attempt {attempt}/{max_attempts} "
            f"with {len(remaining_records)} requests."
        )
        next_remaining_records: List[Dict[str, Any]] = []
        chunks = chunk_records(remaining_records, args.batch_chunk_size)
        total_chunks = len(chunks)
        for chunk_index, chunk in chunks:
            suffix = f"attempt{attempt:02d}"
            if chunk_index is not None:
                suffix = f"{suffix}_part{chunk_index:03d}"
                print(
                    f"Submitting persona batch chunk {chunk_index}/{total_chunks} "
                    f"with {len(chunk)} requests."
                )

            input_path = batch_dir / f"user_persona_requests_{suffix}.jsonl"
            output_path = batch_dir / f"user_persona_output_{suffix}.jsonl"
            error_path = batch_dir / f"user_persona_errors_{suffix}.jsonl"
            for path in (output_path, error_path):
                if path.exists():
                    path.unlink()
            write_batch_requests(input_path, [record["request"] for record in chunk])

            try:
                submit_and_wait_batch(
                    backend=backend,
                    input_path=input_path,
                    stage=f"user_persona_{suffix}",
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
                        "No persona batch results were loaded from "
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
                print(f"  persona batch chunk failed: {common.clip(str(exc), 240)}")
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
                    target_input=record["target_input"],
                    valid=False,
                    skipped=False,
                    backend="gpt",
                    model=args.model,
                    attempt_count=max_attempts,
                    error=record.get("last_error", "Persona batch request failed."),
                )
            )
    return rows, results


def build_personas_gpt_direct(
    *,
    target_inputs: List[Dict[str, Any]],
    template_text: str,
    backend: OpenAIBackend,
    args: argparse.Namespace,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rows: List[Dict[str, Any]] = []
    results: List[Dict[str, Any]] = []
    max_attempts = max(0, args.max_retries) + 1
    total = len(target_inputs)
    for display_index, target_input in enumerate(target_inputs, start=1):
        instance_id = target_input["instance_id"]
        print(
            f"[{display_index}/{total}] building persona for "
            f"{target_input['user_id']}/{instance_id}"
        )
        prompt = render_user_prompt(template_text, target_input)
        last_error: Optional[str] = None
        for attempt in range(1, max_attempts + 1):
            try:
                parsed = try_parse_json_object(backend.generate(SYSTEM_PROMPT, prompt))
                if parsed is None:
                    raise ValueError("Model output is not a valid JSON object.")
                rows.append(normalize_persona_output(target_input=target_input, parsed=parsed))
                results.append(
                    result_row(
                        target_input=target_input,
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
                    f"  attempt {attempt}/{max_attempts} failed for instance_id={instance_id}: "
                    f"{common.clip(last_error, 240)}"
                )
        else:
            results.append(
                result_row(
                    target_input=target_input,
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
    target_inputs: List[Dict[str, Any]],
    template_text: str,
    output_file: Path,
    args: argparse.Namespace,
) -> Path:
    batch_dir = batch_artifact_dir(args, output_file)
    batch_dir.mkdir(parents=True, exist_ok=True)
    requests: List[Dict[str, Any]] = []
    for display_index, target_input in enumerate(target_inputs, start=1):
        prompt = render_user_prompt(template_text, target_input)
        requests.append(
            dry_run_batch_request(
                custom_id=custom_id_for_target(display_index, target_input),
                args=args,
                user_prompt=prompt,
            )
        )
    request_path = batch_dir / "user_persona_requests_dry_run.jsonl"
    write_batch_requests(request_path, requests)
    return request_path


def write_output_rows(
    output_file: Path,
    rows_by_key: Dict[str, Dict[str, Any]],
    target_order: List[str],
) -> None:
    common.write_jsonl(output_file, [rows_by_key[key] for key in target_order if key in rows_by_key])


def main() -> None:
    args = parse_args()
    target_dir = args.target_dir
    persona_file = args.persona_file
    output_file = args.output_file
    output_file.parent.mkdir(parents=True, exist_ok=True)

    template_text = common.read_text(args.prompt)
    for required_variable in ("task", "full_persona"):
        if required_variable not in template_text:
            raise ValueError(f"Prompt must include the Jinja2 variable {required_variable}.")

    personas = load_personas(persona_file)
    all_target_inputs = load_target_inputs(target_dir, personas)
    target_inputs = selected_target_inputs(all_target_inputs, args)
    all_target_inputs_by_key = {instance_key(item): item for item in all_target_inputs}
    selected_keys = {instance_key(item) for item in target_inputs}

    print(
        f"Loaded {len(all_target_inputs)} target instances from {target_dir}; "
        f"loaded {len(personas)} personas from {persona_file}; "
        f"selected {len(target_inputs)} instances."
    )
    if target_inputs:
        first = target_inputs[0]
        first_persona = strip_user_id_keys(first["persona"])
        print(
            f"First selected target: {first['user_id']}/{first['instance_id']} "
            f"domain={first.get('domain')!r} task_id={first.get('task_id')!r}."
        )
        print(
            "First prompt persona top-level keys: "
            + ", ".join(sorted(str(key) for key in first_persona.keys()))
        )

    if args.dry_run:
        print(
            f"Dry run complete: selected {len(target_inputs)} persona requests "
            f"using model={args.model}."
        )
        if args.write_dry_run_requests:
            request_path = write_dry_run_requests(
                target_inputs=target_inputs,
                template_text=template_text,
                output_file=output_file,
                args=args,
            )
            print(f"Wrote dry-run batch request JSONL: {request_path}")
        return

    existing_rows = read_valid_existing_rows(output_file, all_target_inputs_by_key)
    results: List[Dict[str, Any]] = []
    if not args.overwrite:
        for target_input in target_inputs:
            key = instance_key(target_input)
            if key in existing_rows:
                results.append(
                    result_row(
                        target_input=target_input,
                        valid=True,
                        skipped=True,
                        backend="gpt",
                        model=args.model,
                        attempt_count=0,
                        error=None,
                    )
                )
                print(f"Skipping instance_id={key}: valid persona row already exists.")

    pending_inputs = [
        item
        for item in target_inputs
        if args.overwrite or instance_key(item) not in existing_rows
    ]

    generated_rows: List[Dict[str, Any]] = []
    if pending_inputs:
        backend = build_backend(args)
        if args.batch:
            generated_rows, generated_results = build_personas_gpt_batch(
                target_inputs=pending_inputs,
                template_text=template_text,
                output_file=output_file,
                backend=backend,
                args=args,
            )
        else:
            generated_rows, generated_results = build_personas_gpt_direct(
                target_inputs=pending_inputs,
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
        rows_by_key[str(row["instance_id"])] = row
    write_output_rows(output_file, rows_by_key, [instance_key(item) for item in all_target_inputs])

    summary_path = output_file.parent / "_user_persona_per_instance_results.jsonl"
    common.write_jsonl(summary_path, results)
    print(f"Done. Instance-level user personas saved to: {output_file}")
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
