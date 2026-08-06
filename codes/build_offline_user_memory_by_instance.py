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
DEFAULT_INPUT_FILE = (
    PROJECT_ROOT / "data/offline_target_renderings/user_canonical_values_with_metadata.jsonl"
)
DEFAULT_RENDERING_FILE = (
    PROJECT_ROOT / "data/offline_target_renderings/valid_target_renderings.jsonl"
)
DEFAULT_PROMPT = PROJECT_ROOT / "prompts/3-4_offline_user_memory.jinja2"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data/offline_target_renderings"
DEFAULT_OUTPUT_NAME = "offline_user_memory_by_instance_gpt54.jsonl"
DEFAULT_MODEL = "gpt-5.4"

SYSTEM_PROMPT = (
    "You are a careful user memory extraction assistant. "
    "Return ONLY one valid JSON object that matches the requested schema."
)
CONFIDENCE_VALUES = {"high", "medium", "low"}
NO_VALUE_MEMORY = "NO_VALUE"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build leave-one-instance-out user memories from canonical values.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input-file", type=Path, default=DEFAULT_INPUT_FILE)
    parser.add_argument("--rendering-file", type=Path, default=DEFAULT_RENDERING_FILE)
    parser.add_argument(
        "--refresh-input-from-renderings",
        action="store_true",
        help="Rewrite input-file from rendering-file before selecting instance memories.",
    )
    parser.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--output-file",
        default=None,
        help="Defaults to output-dir/offline_user_memory_by_instance_gpt54.jsonl.",
    )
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
    parser.add_argument("--max-output-tokens", type=int, default=512)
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


def output_file_from_args(args: argparse.Namespace) -> Path:
    if args.output_file:
        return Path(args.output_file)
    return args.output_dir / DEFAULT_OUTPUT_NAME


def instance_sort_key(item: Dict[str, Any]) -> Tuple[Tuple[int, Any], Tuple[int, Any]]:
    return (common.user_sort_key(str(item["user_id"])), common.value_sort_key(item["instance_id"]))


def instance_key(item: Dict[str, Any]) -> Tuple[str, str]:
    return (str(item["user_id"]), str(item["instance_id"]))


def build_canonical_values_from_renderings(rendering_file: Path) -> List[Dict[str, Any]]:
    by_user: Dict[str, List[Dict[str, Any]]] = {}
    total_values = 0
    for row in common.read_jsonl_rows(rendering_file):
        user_id = row.get("user_id")
        instance_id = row.get("instance_id")
        if not isinstance(user_id, str) or not user_id.strip() or instance_id is None:
            raise ValueError(f"Rendering row is missing user_id or instance_id: {rendering_file}")
        renderings = row.get("valid_target_renderings")
        if not isinstance(renderings, dict):
            raise ValueError(f"Rendering row {instance_id} has invalid valid_target_renderings.")

        values: Dict[str, Dict[str, str]] = {}
        for target_id in sorted(renderings.keys()):
            rendering = renderings[target_id]
            if not isinstance(rendering, dict):
                raise ValueError(f"Rendering {instance_id}/{target_id} must be an object.")
            slot = rendering.get("slot")
            canonical_value = rendering.get("canonical_value")
            if not isinstance(slot, str) or not slot.strip():
                raise ValueError(f"Rendering {instance_id}/{target_id} is missing slot.")
            if not isinstance(canonical_value, str) or not canonical_value.strip():
                raise ValueError(f"Rendering {instance_id}/{target_id} is missing canonical_value.")
            values[str(target_id)] = {
                "slot": slot.strip(),
                "canonical_value": canonical_value.strip(),
            }
        total_values += len(values)

        by_user.setdefault(user_id.strip(), []).append(
            {
                "instance_id": instance_id,
                "domain": row.get("domain"),
                "task_id": row.get("task_id"),
                "task": row.get("task"),
                "values": values,
            }
        )

    canonical_rows: List[Dict[str, Any]] = []
    for user_id in sorted(by_user, key=common.user_sort_key):
        instances = sorted(
            by_user[user_id],
            key=lambda item: common.value_sort_key(item.get("instance_id")),
        )
        canonical_rows.append({"user_id": user_id, "values_per_instance": instances})
    print(
        f"Built canonical values from {rendering_file}: "
        f"{len(canonical_rows)} users, "
        f"{sum(len(row['values_per_instance']) for row in canonical_rows)} instances, "
        f"{total_values} values."
    )
    return canonical_rows


def flatten_instance_values(user_id: str, instance: Dict[str, Any]) -> List[Dict[str, str]]:
    if "instance_id" not in instance:
        raise ValueError(f"{user_id}: instance is missing instance_id.")
    instance_id = str(instance["instance_id"]).strip()
    domain = instance.get("domain")
    values = instance.get("values")
    if not isinstance(domain, str):
        raise ValueError(f"{user_id} instance {instance_id}: domain must be a string.")
    if not isinstance(values, dict):
        raise ValueError(f"{user_id} instance {instance_id}: values must be an object.")

    flattened: List[Dict[str, str]] = []
    for target_id in sorted(values.keys()):
        target_value = values[target_id]
        if not isinstance(target_value, dict):
            raise ValueError(
                f"{user_id} instance {instance_id} target {target_id}: value must be an object."
            )
        slot = target_value.get("slot")
        canonical_value = target_value.get("canonical_value")
        if not isinstance(slot, str) or not slot.strip():
            raise ValueError(f"{user_id} instance {instance_id} target {target_id}: missing slot.")
        if not isinstance(canonical_value, str) or not canonical_value.strip():
            raise ValueError(
                f"{user_id} instance {instance_id} target {target_id}: missing canonical_value."
            )
        flattened.append(
            {
                "id": f"{instance_id}:{target_id}",
                "domain": domain,
                "slot": slot,
                "value": canonical_value,
            }
        )
    return flattened


def load_instance_inputs(input_file: Path) -> List[Dict[str, Any]]:
    instance_inputs: List[Dict[str, Any]] = []
    seen_instance_keys: Set[Tuple[str, str]] = set()
    seen_evidence_ids: Set[str] = set()

    for row in common.read_jsonl_rows(input_file):
        user_id = row.get("user_id")
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("Input row is missing non-empty user_id.")
        user_id = user_id.strip()

        instances = row.get("values_per_instance")
        if not isinstance(instances, list):
            raise ValueError(f"{user_id}: values_per_instance must be a list.")
        sorted_instances = sorted(
            instances,
            key=lambda item: common.value_sort_key(
                item.get("instance_id") if isinstance(item, dict) else ""
            ),
        )

        per_instance_values: List[Dict[str, Any]] = []
        for instance in sorted_instances:
            if not isinstance(instance, dict):
                raise ValueError(f"{user_id}: each values_per_instance item must be an object.")
            flattened_values = flatten_instance_values(user_id, instance)
            instance_id = instance["instance_id"]
            key = (user_id, str(instance_id))
            if key in seen_instance_keys:
                raise ValueError(f"Duplicate user/instance key in input: {key}")
            seen_instance_keys.add(key)
            for value in flattened_values:
                evidence_id = value["id"]
                if evidence_id in seen_evidence_ids:
                    raise ValueError(f"Duplicate evidence id in input: {evidence_id}")
                seen_evidence_ids.add(evidence_id)
            per_instance_values.append({"instance_id": instance_id, "values": flattened_values})

        all_user_values = [value for item in per_instance_values for value in item["values"]]
        for item in per_instance_values:
            excluded_ids = {value["id"] for value in item["values"]}
            prompt_values = [
                value for value in all_user_values if value["id"] not in excluded_ids
            ]
            instance_inputs.append(
                {
                    "user_id": user_id,
                    "instance_id": item["instance_id"],
                    "values_json_list": prompt_values,
                    "evidence_ids": {value["id"] for value in prompt_values},
                    "excluded_value_ids": excluded_ids,
                }
            )
    return sorted(instance_inputs, key=instance_sort_key)


def selected_instance_inputs(
    instance_inputs: List[Dict[str, Any]],
    args: argparse.Namespace,
) -> List[Dict[str, Any]]:
    requested_users = common.requested_values(args.user_ids, repeated_values=args.user_id)
    requested_instances = common.requested_values(args.instance_ids, repeated_values=args.instance_id)
    selected = [
        item
        for item in instance_inputs
        if (not requested_users or item["user_id"] in requested_users)
        and (not requested_instances or str(item["instance_id"]) in requested_instances)
    ]
    selected = sorted(selected, key=instance_sort_key)
    if args.sample_k >= 0:
        selected = selected[: args.sample_k]
    return selected


def render_user_prompt(template_text: str, values_json_list: List[Dict[str, str]]) -> str:
    return Template(template_text).render(
        values_json_list=json.dumps(values_json_list, ensure_ascii=False, indent=2)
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


def normalize_memory_output(
    *,
    user_id: str,
    instance_id: Any,
    parsed: Dict[str, Any],
    evidence_ids: Set[str],
) -> Dict[str, Any]:
    required_fields = {"profile_memory", "supporting_value_ids", "confidence"}
    parsed_fields = set(parsed.keys())
    if parsed_fields != required_fields:
        missing = sorted(required_fields - parsed_fields)
        extra = sorted(parsed_fields - required_fields)
        raise ValueError(
            "Model output must contain exactly profile_memory, supporting_value_ids, "
            f"and confidence; missing={missing}, extra={extra}"
        )

    profile_memory = parsed["profile_memory"]
    if not isinstance(profile_memory, str) or not profile_memory.strip():
        raise ValueError("profile_memory must be a non-empty string.")
    profile_memory = profile_memory.strip()

    supporting_value_ids = parsed["supporting_value_ids"]
    if not isinstance(supporting_value_ids, list):
        raise ValueError("supporting_value_ids must be a list.")
    normalized_ids: List[str] = []
    seen_ids: Set[str] = set()
    for raw_id in supporting_value_ids:
        if not isinstance(raw_id, str) or not raw_id.strip():
            raise ValueError("supporting_value_ids must contain non-empty strings only.")
        evidence_id = raw_id.strip()
        if evidence_id not in evidence_ids:
            raise ValueError(
                f"supporting_value_id is not in this instance prompt input: {evidence_id}"
            )
        if evidence_id in seen_ids:
            continue
        seen_ids.add(evidence_id)
        normalized_ids.append(evidence_id)

    confidence = parsed["confidence"]
    if confidence not in CONFIDENCE_VALUES:
        raise ValueError("confidence must be one of: high, medium, low.")

    return {
        "instance_id": instance_id,
        "user_id": user_id,
        "profile_memory": profile_memory,
        "supporting_value_ids": normalized_ids,
        "confidence": confidence,
    }


def no_value_row(instance_input: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "instance_id": instance_input["instance_id"],
        "user_id": instance_input["user_id"],
        "profile_memory": NO_VALUE_MEMORY,
        "supporting_value_ids": [],
        "confidence": "low",
    }


def read_valid_existing_rows(
    output_file: Path,
    evidence_ids_by_key: Dict[Tuple[str, str], Set[str]],
) -> Dict[Tuple[str, str], Dict[str, Any]]:
    if not output_file.exists():
        return {}

    valid_rows: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for row in common.read_jsonl_rows(output_file):
        user_id = row.get("user_id")
        instance_id = row.get("instance_id")
        if not isinstance(user_id, str) or instance_id is None:
            continue
        key = (user_id, str(instance_id))
        if key not in evidence_ids_by_key:
            continue
        parsed = {
            "profile_memory": row.get("profile_memory"),
            "supporting_value_ids": row.get("supporting_value_ids"),
            "confidence": row.get("confidence"),
        }
        try:
            valid_rows[key] = normalize_memory_output(
                user_id=user_id,
                instance_id=instance_id,
                parsed=parsed,
                evidence_ids=evidence_ids_by_key[key],
            )
        except Exception as exc:
            print(f"Existing row for {user_id}/{instance_id} is invalid: {exc}")
    return valid_rows


def read_existing_rows_preserving_unselected(
    output_file: Path,
    selected_keys: Set[Tuple[str, str]],
) -> Tuple[Dict[Tuple[str, str], Dict[str, Any]], List[Tuple[str, str]]]:
    rows_by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    order: List[Tuple[str, str]] = []
    if not output_file.exists():
        return rows_by_key, order

    for row in common.read_jsonl_rows(output_file):
        user_id = row.get("user_id")
        instance_id = row.get("instance_id")
        if not isinstance(user_id, str) or instance_id is None:
            continue
        key = (user_id, str(instance_id))
        if key in selected_keys:
            continue
        if key not in rows_by_key:
            order.append(key)
        rows_by_key[key] = row
    return rows_by_key, order


def result_row(
    *,
    instance_input: Dict[str, Any],
    valid: bool,
    skipped: bool,
    backend: str,
    model: str,
    attempt_count: int,
    error: Optional[str],
) -> Dict[str, Any]:
    return {
        "instance_id": instance_input["instance_id"],
        "user_id": instance_input["user_id"],
        "valid": valid,
        "skipped": skipped,
        "backend": backend,
        "model": model,
        "value_count": len(instance_input["values_json_list"]),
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


def custom_id_for_instance(display_index: int, instance_input: Dict[str, Any]) -> str:
    return (
        f"user-memory-{display_index}-"
        f"{sanitize_custom_id(instance_input['user_id'])}-"
        f"instance-{sanitize_custom_id(instance_input['instance_id'])}"
    )


def prepare_batch_records(
    *,
    instance_inputs: List[Dict[str, Any]],
    template_text: str,
    backend: OpenAIBackend,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    total = len(instance_inputs)
    for display_index, instance_input in enumerate(instance_inputs, start=1):
        user_id = instance_input["user_id"]
        instance_id = instance_input["instance_id"]
        print(
            f"[{display_index}/{total}] preparing instance-memory batch request "
            f"{user_id}/{instance_id}"
        )
        prompt = render_user_prompt(template_text, instance_input["values_json_list"])
        custom_id = custom_id_for_instance(display_index, instance_input)
        records.append(
            {
                "custom_id": custom_id,
                "instance_input": instance_input,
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
        instance_input = record["instance_input"]
        user_id = instance_input["user_id"]
        instance_id = instance_input["instance_id"]
        try:
            batch_result = batch_results.get(record["custom_id"])
            if batch_result is None:
                raise ValueError("No instance-memory batch result found for custom_id.")
            if not batch_result.get("ok"):
                raise ValueError(str(batch_result.get("error")))

            parsed = try_parse_json_object(str(batch_result["text"]))
            if parsed is None:
                raise ValueError("Model output is not a valid JSON object.")
            rows.append(
                normalize_memory_output(
                    user_id=user_id,
                    instance_id=instance_id,
                    parsed=parsed,
                    evidence_ids=instance_input["evidence_ids"],
                )
            )
            results.append(
                result_row(
                    instance_input=instance_input,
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
                f"  instance-memory batch result failed for {user_id}/{instance_id}: "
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


def batch_artifact_dir(args: argparse.Namespace, output_dir: Path) -> Path:
    if args.batch_job_dir:
        return Path(args.batch_job_dir)
    return output_dir / "_batch_user_memory_gpt" / time.strftime("%Y%m%d-%H%M%S")


def build_user_memory_gpt_batch(
    *,
    instance_inputs: List[Dict[str, Any]],
    template_text: str,
    output_dir: Path,
    backend: OpenAIBackend,
    args: argparse.Namespace,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    batch_dir = batch_artifact_dir(args, output_dir)
    batch_dir.mkdir(parents=True, exist_ok=True)
    print(f"Using OpenAI Batch API artifacts under: {batch_dir}")

    records = prepare_batch_records(
        instance_inputs=instance_inputs,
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
            f"Submitting instance-memory batch attempt {attempt}/{max_attempts} "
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
                    f"Submitting instance-memory batch chunk {chunk_index}/{total_chunks} "
                    f"with {len(chunk)} requests."
                )

            input_path = batch_dir / f"user_memory_requests_{suffix}.jsonl"
            output_path = batch_dir / f"user_memory_output_{suffix}.jsonl"
            error_path = batch_dir / f"user_memory_errors_{suffix}.jsonl"
            for path in (output_path, error_path):
                if path.exists():
                    path.unlink()
            write_batch_requests(input_path, [record["request"] for record in chunk])

            try:
                submit_and_wait_batch(
                    backend=backend,
                    input_path=input_path,
                    stage=f"user_memory_{suffix}",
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
                        "No instance-memory batch results were loaded from "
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
                print(f"  instance-memory batch chunk failed: {common.clip(str(exc), 240)}")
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
                    instance_input=record["instance_input"],
                    valid=False,
                    skipped=False,
                    backend="gpt",
                    model=args.model,
                    attempt_count=max_attempts,
                    error=record.get("last_error", "Instance-memory batch request failed."),
                )
            )
    return rows, results


def build_user_memory_gpt_direct(
    *,
    instance_inputs: List[Dict[str, Any]],
    template_text: str,
    backend: OpenAIBackend,
    args: argparse.Namespace,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rows: List[Dict[str, Any]] = []
    results: List[Dict[str, Any]] = []
    max_attempts = max(0, args.max_retries) + 1
    for display_index, instance_input in enumerate(instance_inputs, start=1):
        user_id = instance_input["user_id"]
        instance_id = instance_input["instance_id"]
        print(f"[{display_index}/{len(instance_inputs)}] building memory for {user_id}/{instance_id}")
        prompt = render_user_prompt(template_text, instance_input["values_json_list"])
        last_error: Optional[str] = None
        for attempt in range(1, max_attempts + 1):
            try:
                parsed = try_parse_json_object(backend.generate(SYSTEM_PROMPT, prompt))
                if parsed is None:
                    raise ValueError("Model output is not a valid JSON object.")
                rows.append(
                    normalize_memory_output(
                        user_id=user_id,
                        instance_id=instance_id,
                        parsed=parsed,
                        evidence_ids=instance_input["evidence_ids"],
                    )
                )
                results.append(
                    result_row(
                        instance_input=instance_input,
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
                    f"  attempt {attempt}/{max_attempts} failed for {user_id}/{instance_id}: "
                    f"{common.clip(last_error, 240)}"
                )
        else:
            results.append(
                result_row(
                    instance_input=instance_input,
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
    instance_inputs: List[Dict[str, Any]],
    template_text: str,
    output_dir: Path,
    args: argparse.Namespace,
) -> Path:
    batch_dir = batch_artifact_dir(args, output_dir)
    batch_dir.mkdir(parents=True, exist_ok=True)
    requests: List[Dict[str, Any]] = []
    for display_index, instance_input in enumerate(instance_inputs, start=1):
        prompt = render_user_prompt(template_text, instance_input["values_json_list"])
        requests.append(
            dry_run_batch_request(
                custom_id=custom_id_for_instance(display_index, instance_input),
                args=args,
                user_prompt=prompt,
            )
        )
    request_path = batch_dir / "user_memory_requests_dry_run.jsonl"
    write_batch_requests(request_path, requests)
    return request_path


def write_output_rows(
    output_file: Path,
    rows_by_key: Dict[Tuple[str, str], Dict[str, Any]],
    instance_order: List[Tuple[str, str]],
) -> None:
    common.write_jsonl(output_file, [rows_by_key[key] for key in instance_order if key in rows_by_key])


def main() -> None:
    args = parse_args()
    input_file = Path(args.input_file)
    output_dir = Path(args.output_dir)
    output_file = output_file_from_args(args)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.refresh_input_from_renderings:
        canonical_rows = build_canonical_values_from_renderings(Path(args.rendering_file))
        common.write_jsonl(input_file, canonical_rows)
        print(f"Refreshed canonical memory input: {input_file}")

    template_text = common.read_text(args.prompt)
    if "values_json_list" not in template_text:
        raise ValueError("Prompt must include the Jinja2 variable values_json_list.")

    all_instance_inputs = load_instance_inputs(input_file)
    instance_inputs = selected_instance_inputs(all_instance_inputs, args)
    instance_order = [instance_key(item) for item in instance_inputs]
    selected_keys = set(instance_order)
    evidence_ids_by_key = {instance_key(item): item["evidence_ids"] for item in instance_inputs}
    zero_value_inputs = [item for item in instance_inputs if not item["values_json_list"]]
    model_inputs = [item for item in instance_inputs if item["values_json_list"]]

    print(
        f"Loaded {len(all_instance_inputs)} target instances from {input_file}; "
        f"selected {len(instance_inputs)} instances."
    )
    print(
        f"Prepared {len(model_inputs)} model-backed requests and "
        f"{len(zero_value_inputs)} NO_VALUE rows."
    )
    if instance_inputs:
        first = instance_inputs[0]
        print(
            f"First selected target: {first['user_id']}/{first['instance_id']} "
            f"with {len(first['values_json_list'])} prompt input values."
        )
        if first["values_json_list"]:
            print(
                "First prompt input value: "
                + json.dumps(first["values_json_list"][0], ensure_ascii=False)
            )

    if args.dry_run:
        total_values = sum(len(item["values_json_list"]) for item in instance_inputs)
        print(
            f"Dry run complete: selected {len(instance_inputs)} target instances, "
            f"{len(model_inputs)} batch requests, {len(zero_value_inputs)} NO_VALUE rows, "
            f"and {total_values} flattened prompt values."
        )
        if args.write_dry_run_requests:
            request_path = write_dry_run_requests(
                instance_inputs=model_inputs,
                template_text=template_text,
                output_dir=output_dir,
                args=args,
            )
            print(f"Wrote dry-run batch request JSONL: {request_path}")
        return

    preserved_rows, preserved_order = read_existing_rows_preserving_unselected(
        output_file,
        selected_keys,
    )
    existing_rows: Dict[Tuple[str, str], Dict[str, Any]] = {}
    results: List[Dict[str, Any]] = []
    if not args.overwrite:
        existing_rows = read_valid_existing_rows(output_file, evidence_ids_by_key)
        for instance_input in instance_inputs:
            key = instance_key(instance_input)
            if key in existing_rows:
                results.append(
                    result_row(
                        instance_input=instance_input,
                        valid=True,
                        skipped=True,
                        backend="gpt",
                        model=args.model,
                        attempt_count=0,
                        error=None,
                    )
                )
                print(
                    "Skipping target "
                    f"{instance_input['user_id']}/{instance_input['instance_id']}: "
                    "valid memory row already exists."
                )

    pending_inputs = [
        item for item in instance_inputs if args.overwrite or instance_key(item) not in existing_rows
    ]
    generated_rows: List[Dict[str, Any]] = []
    for instance_input in pending_inputs:
        if instance_input["values_json_list"]:
            continue
        generated_rows.append(no_value_row(instance_input))
        results.append(
            result_row(
                instance_input=instance_input,
                valid=True,
                skipped=False,
                backend="none",
                model=NO_VALUE_MEMORY,
                attempt_count=0,
                error=None,
            )
        )

    pending_model_inputs = [item for item in pending_inputs if item["values_json_list"]]
    if pending_model_inputs:
        backend = build_backend(args)
        if args.batch:
            model_rows, generated_results = build_user_memory_gpt_batch(
                instance_inputs=pending_model_inputs,
                template_text=template_text,
                output_dir=output_dir,
                backend=backend,
                args=args,
            )
        else:
            model_rows, generated_results = build_user_memory_gpt_direct(
                instance_inputs=pending_model_inputs,
                template_text=template_text,
                backend=backend,
                args=args,
            )
        generated_rows.extend(model_rows)
        results.extend(generated_results)

    rows_by_key = dict(preserved_rows)
    rows_by_key.update(existing_rows)
    for row in generated_rows:
        rows_by_key[(row["user_id"], str(row["instance_id"]))] = row
    write_output_rows(output_file, rows_by_key, preserved_order + instance_order)

    summary_path = output_dir / "_offline_user_memory_results.jsonl"
    common.write_jsonl(summary_path, results)
    print(f"Done. Instance-level user memories saved to: {output_file}")
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
