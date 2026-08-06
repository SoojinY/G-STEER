#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import builtins
import fcntl
import json
import os
import re
import time
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

from jinja2 import Template

from utils import common
from utils.llm import QwenBackend
from utils.paths import package_root


def print(*args: Any, **kwargs: Any) -> None:
    kwargs.setdefault("flush", True)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    builtins.print(f"[{timestamp}]", *args, **kwargs)


RUN_ID = os.environ.get("RENDERING_RUN_ID") or os.environ.get("SLURM_JOB_ID") or uuid.uuid4().hex[:12]
SLURM_JOB_ID = os.environ.get("SLURM_JOB_ID")

PROJECT_ROOT = package_root()
DEFAULT_TARGET_DIR = PROJECT_ROOT / "data/elicitation_targets_valid"
DEFAULT_PROMPT = PROJECT_ROOT / "prompts/3-1_offline_train_data_rendering.jinja2"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data/offline_target_renderings"
DEFAULT_OUTPUT_FILE_NAME = "valid_target_renderings.jsonl"
DEFAULT_QWEN_MODEL_PATH = "Qwen/Qwen3-32B"
DEFAULT_MAX_NEW_TOKENS = 2048

SYSTEM_PROMPT = (
    "You are a careful elicitation target rendering assistant. "
    "Return ONLY one valid JSON object that follows the requested format."
)

PROMPT_TARGET_FIELDS = [
    "criterion",
    "explanation",
    "elicitation_target",
    "question_seed",
    "answer_seed",
    "option_hints",
]

RENDERING_FIELDS = [
    "slot",
    "purpose",
    "canonical_value",
    "ask_question",
    "retrieval_phrase",
]

RecordKey = Tuple[str]
canonical_id = common.canonical_id


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Render KEEP elicitation targets into instance-level JSON "
            "objects keyed by target_id."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--target-dir", type=Path, default=DEFAULT_TARGET_DIR)
    parser.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for the single JSONL output file and run artifacts.",
    )
    parser.add_argument(
        "--output-file",
        type=str,
        default="",
        help=(
            "Single JSONL output path. Defaults to "
            f"<output-dir>/{DEFAULT_OUTPUT_FILE_NAME}."
        ),
    )
    parser.add_argument("--sample-k", type=int, default=-1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--instance-id", action="append", default=[])
    parser.add_argument(
        "--instance-ids",
        type=str,
        default="",
        help="Comma-separated instance ids to process, e.g. 1,2,3.",
    )
    parser.add_argument("--model-path", type=str, default=DEFAULT_QWEN_MODEL_PATH)
    parser.add_argument("--model-cache-dir", type=str, default=None)
    parser.add_argument("--device-map", type=str, default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-retries", type=int, default=2)
    return parser.parse_args()


def requested_instance_ids(args: argparse.Namespace) -> Set[str]:
    requested = {canonical_id(value) for value in args.instance_id if canonical_id(value)}
    for value in args.instance_ids.split(","):
        value = canonical_id(value)
        if value:
            requested.add(value)
    return requested


def selected_instance_paths(args: argparse.Namespace) -> List[Path]:
    target_paths = common.list_input_paths(args.target_dir)
    requested_ids = requested_instance_ids(args)

    selected_paths: List[Path] = []
    for path in target_paths:
        instance_id = canonical_id(path.stem)
        if requested_ids and instance_id not in requested_ids:
            continue
        selected_paths.append(path)

    return common.select_paths(selected_paths, args.sample_k, shuffle=False, seed=42)


def resolve_output_file(args: argparse.Namespace) -> Path:
    if args.output_file:
        return Path(args.output_file)
    return Path(args.output_dir) / DEFAULT_OUTPUT_FILE_NAME


def task_from_payload(payload: Dict[str, Any]) -> str:
    task = payload.get("task")
    if not isinstance(task, str) or not task.strip():
        instance_id = payload.get("instance_id", "<unknown>")
        raise ValueError(f"Target payload for instance_id={instance_id} is missing task.")
    return task.strip()


def base_instance_output(payload: Dict[str, Any], *, include_metadata: bool) -> Dict[str, Any]:
    obj = {
        "instance_id": payload.get("instance_id"),
        "domain": payload.get("domain"),
        "task_id": payload.get("task_id"),
        "user_id": payload.get("user_id"),
        "task": task_from_payload(payload),
        "valid_target_renderings": {},
    }
    if include_metadata:
        obj["valid_target_metadata"] = {}
    return obj


def ensure_instance_output_shape(obj: Dict[str, Any], *, include_metadata: bool) -> None:
    renderings = obj.get("valid_target_renderings")
    if not isinstance(renderings, dict):
        raise ValueError("Instance output must contain valid_target_renderings object.")
    if include_metadata and "valid_target_metadata" not in obj:
        obj["valid_target_metadata"] = {}
    if include_metadata and not isinstance(obj.get("valid_target_metadata"), dict):
        raise ValueError("Instance output valid_target_metadata must be an object.")


def read_instance_output(path: Path, *, include_metadata: bool, skip_invalid: bool) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as file:
            obj = json.load(file)
        if not isinstance(obj, dict):
            raise ValueError("Instance output JSON must be an object.")
        ensure_instance_output_shape(obj, include_metadata=include_metadata)
        return obj
    except Exception as exc:
        if skip_invalid:
            print(f"Warning: dropping invalid existing output {path}: {exc}")
            return None
        raise ValueError(f"Invalid existing output {path}: {exc}. Rerun with --overwrite.") from exc


def read_instance_outputs_jsonl(
    path: Path,
    *,
    include_metadata: bool,
    skip_invalid: bool,
) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    if not path.exists():
        return {}, []

    outputs: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    with open(path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    raise ValueError("row is not an object")
                ensure_instance_output_shape(obj, include_metadata=include_metadata)
            except Exception as exc:
                message = f"Invalid JSONL row in existing output {path}:{line_number}: {exc}"
                if skip_invalid:
                    print(f"Warning: {message}; dropping row because --overwrite is set.")
                    continue
                raise ValueError(f"{message}. Rerun with --overwrite to replace it.") from exc

            instance_label = canonical_id(obj.get("instance_id"))
            if not instance_label:
                message = f"Existing JSONL row is missing instance_id: {path}:{line_number}"
                if skip_invalid:
                    print(f"Warning: {message}; dropping row because --overwrite is set.")
                    continue
                raise ValueError(message)
            if instance_label not in outputs:
                order.append(instance_label)
            outputs[instance_label] = obj
    return outputs, order


@contextmanager
def locked_output_path(path: Path) -> Iterator[None]:
    lock_path = path.with_name(f"{path.name}.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "w", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def write_outputs_jsonl_atomic(
    path: Path,
    outputs_by_instance: Dict[str, Dict[str, Any]],
    output_order: Sequence[str],
    *,
    only_with_renderings: bool = False,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    seen: Set[str] = set()
    try:
        with open(temp_path, "w", encoding="utf-8") as file:
            for instance_label in output_order:
                if instance_label in seen:
                    continue
                seen.add(instance_label)
                obj = outputs_by_instance.get(instance_label)
                if obj is None:
                    continue
                if only_with_renderings and not obj.get("valid_target_renderings"):
                    continue
                file.write(json.dumps(obj, ensure_ascii=False) + "\n")
            for instance_label in sorted(set(outputs_by_instance) - seen, key=str):
                obj = outputs_by_instance[instance_label]
                if only_with_renderings and not obj.get("valid_target_renderings"):
                    continue
                file.write(json.dumps(obj, ensure_ascii=False) + "\n")
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def append_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with locked_output_path(path):
        with open(path, "a", encoding="utf-8") as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")


def is_keep_target(target: Dict[str, Any]) -> bool:
    validation = target.get("validation")
    return isinstance(validation, dict) and validation.get("decision") == "KEEP"


def clean_prompt_target(target: Dict[str, Any]) -> Dict[str, Any]:
    cleaned: Dict[str, Any] = {}
    target_id = target.get("target_id", "<unknown>")
    for field in PROMPT_TARGET_FIELDS:
        if field not in target:
            raise ValueError(f"Target {target_id} is missing field {field!r}.")
        cleaned[field] = target[field]

    option_hints = cleaned["option_hints"]
    if not isinstance(option_hints, list):
        raise ValueError(f"Target {target_id} option_hints must be a list.")
    cleaned["option_hints"] = [
        str(option).strip() for option in option_hints if str(option).strip()
    ]
    return cleaned


def metadata_for_target(target: Dict[str, Any], prompt_target: Dict[str, Any]) -> Dict[str, Any]:
    metadata = dict(prompt_target)
    validation = target.get("validation")
    metadata["validation"] = validation if isinstance(validation, dict) else None
    return metadata


def rendering_keys(obj: Dict[str, Any]) -> Set[str]:
    renderings = obj.get("valid_target_renderings")
    if not isinstance(renderings, dict):
        return set()
    return {canonical_id(key) for key in renderings if canonical_id(key)}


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


def validate_rendering(value: Any) -> Dict[str, str]:
    if not isinstance(value, dict):
        raise ValueError("Rendering must be a JSON object.")
    expected = set(RENDERING_FIELDS)
    actual = set(value.keys())
    if actual != expected:
        raise ValueError(
            "Rendering must contain exactly fields "
            f"{RENDERING_FIELDS}; missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}."
        )
    rendering: Dict[str, str] = {}
    for field in RENDERING_FIELDS:
        field_value = value.get(field)
        if not isinstance(field_value, str) or not field_value.strip():
            raise ValueError(f"Rendering field {field!r} must be a non-empty string.")
        rendering[field] = field_value.strip()
    return rendering


def parse_and_validate_rendering(raw_output: str) -> Dict[str, str]:
    parsed = try_parse_json_object(raw_output)
    if parsed is None:
        raise ValueError("Model output is not a valid JSON object.")
    return validate_rendering(parsed)


def render_prompt(template_text: str, *, task: str, elicitation_target: Dict[str, Any]) -> str:
    template = Template(template_text)
    target_json = json.dumps(elicitation_target, ensure_ascii=False, indent=2)
    return template.render(
        task=task,
        task_query=task,
        elicitation_target_json=target_json,
        elicitation_targets_json=target_json,
    )


def result_row(
    *,
    instance_id: Any,
    target_id: Optional[str],
    valid: bool,
    skipped: bool,
    output_path: Path,
    model: str,
    attempt_count: int,
    error: Optional[str],
    mode: str,
) -> Dict[str, Any]:
    return {
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "run_id": RUN_ID,
        "slurm_job_id": SLURM_JOB_ID,
        "instance_id": instance_id,
        "target_id": target_id,
        "valid": valid,
        "skipped": skipped,
        "output_path": str(output_path),
        "backend": "qwen",
        "model": model,
        "attempt_count": attempt_count,
        "mode": mode,
        "error": error,
    }


def write_results_summary(path: Path, results: List[Dict[str, Any]], *, checkpoint: bool) -> None:
    if not results:
        return
    rows_to_write = [row for row in results if not row.get("skipped")]
    omitted_count = len(results) - len(rows_to_write)
    if not rows_to_write:
        if checkpoint and omitted_count:
            print(
                f"Omitted {omitted_count} skipped existing summary rows; "
                f"nothing appended to: {path}"
            )
        return
    append_jsonl(path, rows_to_write)
    if checkpoint:
        message = f"Appended {len(rows_to_write)} summary rows to: {path}"
        if omitted_count:
            message += f" (omitted {omitted_count} skipped existing rows)"
        print(message)


def failed_output_path(output_dir: Path, record: Dict[str, Any]) -> Path:
    instance_label = canonical_id(record.get("instance_label", record["instance_id"]))
    return output_dir / "_failed_outputs" / f"{instance_label}.jsonl"


def write_failed_output(
    *,
    output_dir: Path,
    record: Dict[str, Any],
    args: argparse.Namespace,
    attempt: int,
    error: str,
    raw_output: Optional[str],
) -> None:
    path = failed_output_path(output_dir, record)
    append_jsonl(
        path,
        [
            {
                "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "instance_id": record["instance_id"],
                "target_id": record["target_id"],
                "attempt": attempt,
                "backend": "qwen",
                "model": args.model_path,
                "error": error,
                "raw_output": raw_output,
            }
        ],
    )
    print(
        f"Saved failed raw output for "
        f"{record['instance_id']}/{record['target_id']} "
        f"attempt={attempt} to {path}"
    )


def build_backend(args: argparse.Namespace) -> QwenBackend:
    return QwenBackend(
        model_name_or_path=args.model_path,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        cache_dir=args.model_cache_dir,
        device_map=args.device_map,
    )


def instance_payload_targets(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    targets = payload.get("elicitation_targets")
    if not isinstance(targets, list):
        raise ValueError("Target payload must include an elicitation_targets list.")
    return targets


def output_path_for(output_dir: Path, payload: Dict[str, Any], fallback: str) -> Path:
    return output_dir / f"{canonical_id(payload.get('instance_id', fallback))}.json"


def prepare_records(
    *,
    args: argparse.Namespace,
    input_paths: List[Path],
    template_text: str,
    output_file: Path,
    existing_outputs_by_instance: Dict[str, Dict[str, Any]],
    output_order: List[str],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Dict[str, Any]], Dict[str, int]]:
    records: List[Dict[str, Any]] = []
    results: List[Dict[str, Any]] = []
    outputs_by_instance: Dict[str, Dict[str, Any]] = dict(existing_outputs_by_instance)
    stats = {
        "selected_instances": len(input_paths),
        "selected_keep_targets": 0,
    }

    for input_path in input_paths:
        payload = common.read_json(input_path)
        instance_id = payload.get("instance_id", input_path.stem)
        instance_label = canonical_id(instance_id)
        output_path = output_file
        existing_obj = existing_outputs_by_instance.get(instance_label)
        output_obj = existing_obj or base_instance_output(
            payload,
            include_metadata=False,
        )
        ensure_instance_output_shape(output_obj, include_metadata=False)
        outputs_by_instance[instance_label] = output_obj
        if instance_label not in output_order:
            output_order.append(instance_label)

        keep_metadata_by_id: Dict[str, Dict[str, Any]] = {}
        keep_prompt_by_id: Dict[str, Dict[str, Any]] = {}
        for target_index, target in enumerate(instance_payload_targets(payload), start=1):
            if not isinstance(target, dict):
                raise ValueError(f"Target #{target_index} must be a JSON object.")
            if not is_keep_target(target):
                continue
            target_id = canonical_id(target.get("target_id"))
            if not target_id:
                raise ValueError(f"Target #{target_index} is missing target_id.")
            prompt_target = clean_prompt_target(target)
            keep_prompt_by_id[target_id] = prompt_target
            keep_metadata_by_id[target_id] = metadata_for_target(target, prompt_target)
            stats["selected_keep_targets"] += 1

        existing_keys = rendering_keys(output_obj)
        for target_id, prompt_target in keep_prompt_by_id.items():
            if target_id in existing_keys and not args.overwrite:
                results.append(
                    result_row(
                        instance_id=instance_id,
                        target_id=target_id,
                        valid=True,
                        skipped=True,
                        output_path=output_path,
                        model=args.model_path,
                        attempt_count=0,
                        error=None,
                        mode="existing_or_imported",
                    )
                )
                continue

            records.append(
                {
                    "instance_id": instance_id,
                    "instance_label": instance_label,
                    "task": task_from_payload(payload),
                    "target_id": target_id,
                    "output_path": output_path,
                    "prompt": render_prompt(
                        template_text,
                        task=task_from_payload(payload),
                        elicitation_target=prompt_target,
                    ),
                    "target_metadata": keep_metadata_by_id[target_id],
                }
            )

    return records, results, outputs_by_instance, stats


def save_rendering(
    *,
    output_obj: Dict[str, Any],
    outputs_by_instance: Dict[str, Dict[str, Any]],
    output_order: Sequence[str],
    record: Dict[str, Any],
    rendering: Dict[str, str],
    args: argparse.Namespace,
) -> None:
    output_obj["valid_target_renderings"][record["target_id"]] = rendering
    metadata = output_obj.get("valid_target_metadata")
    if isinstance(metadata, dict):
        metadata[record["target_id"]] = record["target_metadata"]
    with locked_output_path(record["output_path"]):
        write_outputs_jsonl_atomic(
            record["output_path"],
            outputs_by_instance,
            output_order,
            only_with_renderings=True,
        )
    print(f"Wrote rendering for {record['instance_id']}/{record['target_id']} to {record['output_path']}")


def build_renderings(
    *,
    records: List[Dict[str, Any]],
    outputs_by_instance: Dict[str, Dict[str, Any]],
    output_order: Sequence[str],
    backend: QwenBackend,
    output_dir: Path,
    args: argparse.Namespace,
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    max_retries = max(0, args.max_retries)
    max_attempts = max_retries + 1

    for record_index, record in enumerate(records, start=1):
        print(
            f"Starting rendering {record_index}/{len(records)} "
            f"for instance_id={record['instance_id']}, target_id={record['target_id']}."
        )
        last_error: Optional[str] = None
        for attempt in range(1, max_attempts + 1):
            attempt_label = "initial" if attempt == 1 else f"retry {attempt - 1}/{max_retries}"
            raw_output: Optional[str] = None
            try:
                raw_output = backend.generate(SYSTEM_PROMPT, record["prompt"])
                rendering = parse_and_validate_rendering(raw_output)
                output_obj = outputs_by_instance[record["instance_label"]]
                save_rendering(
                    output_obj=output_obj,
                    outputs_by_instance=outputs_by_instance,
                    output_order=output_order,
                    record=record,
                    rendering=rendering,
                    args=args,
                )
                results.append(
                    result_row(
                        instance_id=record["instance_id"],
                        target_id=record["target_id"],
                        valid=True,
                        skipped=False,
                        output_path=record["output_path"],
                        model=args.model_path,
                        attempt_count=attempt,
                        error=None,
                        mode="generated",
                    )
                )
                break
            except Exception as exc:
                last_error = str(exc)
                write_failed_output(
                    output_dir=output_dir,
                    record=record,
                    args=args,
                    attempt=attempt,
                    error=last_error,
                    raw_output=raw_output,
                )
                print(
                    f"  attempt {attempt}/{max_attempts} ({attempt_label}) failed: "
                    f"{common.clip(last_error, 240)}"
                )
        else:
            results.append(
                result_row(
                    instance_id=record["instance_id"],
                    target_id=record["target_id"],
                    valid=False,
                    skipped=False,
                    output_path=record["output_path"],
                    model=args.model_path,
                    attempt_count=max_attempts,
                    error=last_error,
                    mode="generated",
                )
            )
    return results


def print_dry_run_summary(
    *,
    input_paths: List[Path],
    records: List[Dict[str, Any]],
    initial_results: List[Dict[str, Any]],
    stats: Dict[str, int],
) -> None:
    skipped_existing = sum(1 for row in initial_results if row.get("skipped"))
    invalid_inputs = sum(
        1 for row in initial_results if not row.get("valid") and not row.get("skipped")
    )
    print("Dry run summary")
    print(f"  selected_instances: {stats['selected_instances']}")
    print(f"  selected_instance_files: {len(input_paths)}")
    print(f"  selected_keep_targets: {stats['selected_keep_targets']}")
    print(f"  pending_renderings: {len(records)}")
    print(f"  skipped_existing_renderings: {skipped_existing}")
    print(f"  invalid_input_records: {invalid_inputs}")
    for record in records[:10]:
        print(
            "  pending: "
            f"instance_id={record['instance_id']} "
            f"target_id={record['target_id']}"
        )
    if len(records) > 10:
        print(f"  ... {len(records) - 10} more pending renderings")


def main() -> None:
    args = parse_args()

    input_paths = selected_instance_paths(args)
    template_text = common.read_text(args.prompt)
    output_file = resolve_output_file(args)
    output_dir = output_file.parent
    summary_path = output_dir / "_rendering_results.jsonl"
    existing_outputs_by_instance, output_order = read_instance_outputs_jsonl(
        output_file,
        include_metadata=False,
        skip_invalid=args.overwrite,
    )

    records, initial_results, outputs_by_instance, stats = prepare_records(
        args=args,
        input_paths=input_paths,
        template_text=template_text,
        output_file=output_file,
        existing_outputs_by_instance=existing_outputs_by_instance,
        output_order=output_order,
    )

    if args.dry_run:
        print_dry_run_summary(
            input_paths=input_paths,
            records=records,
            initial_results=initial_results,
            stats=stats,
        )
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    if initial_results:
        write_results_summary(summary_path, initial_results, checkpoint=True)

    if records:
        backend = build_backend(args)
        generated_results = build_renderings(
            records=records,
            outputs_by_instance=outputs_by_instance,
            output_order=output_order,
            backend=backend,
            output_dir=output_dir,
            args=args,
        )
        write_results_summary(summary_path, generated_results, checkpoint=True)

    print(f"Done. Rendering outputs saved to: {output_file}")
    print(f"Summary rows appended to: {summary_path}")
    print(f"Finished at {time.strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
