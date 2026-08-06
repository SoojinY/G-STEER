#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Revalidate elicitation targets with the G-STEER validation prompt."""

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from utils import common
from utils import validation as validation_utils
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
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data/elicitation_targets_initial"
DEFAULT_PROMPT = PROJECT_ROOT / "prompts/1_elicitation_target_validation.jinja2"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data/elicitation_targets_valid"
DEFAULT_GPT_MODEL = "gpt-5.4"
ESSENTIAL_BY_DECISION_KEY = "IS_ESSENTIAL"

SYSTEM_PROMPT = (
    "You are a careful elicitation target validation assistant. "
    "Return ONLY one valid JSON array that matches the requested schema."
)

PROMPT_TARGET_FIELDS = [
    "target_id",
    "criterion",
    "explanation",
    "elicitation_target",
    "question_seed",
    "answer_seed",
    "option_hints",
    "selection_reason",
    "effective_weight",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Revalidate elicitation target JSON files with the G-STEER prompt.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Directory containing existing validated {instance_id}.json files.",
    )
    parser.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT, help="Jinja2 prompt.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for revalidated {instance_id}.json outputs and run summary.",
    )
    parser.add_argument(
        "--sample-k",
        type=int,
        default=-1,
        help="Number of files to process; use a negative value for all files.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate outputs that already exist.",
    )

    parser.add_argument("--model", type=str, default=DEFAULT_GPT_MODEL, help="GPT model.")
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="OpenAI API key. Defaults to OPENAI_API_KEY.",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="OpenAI-compatible API base URL. Defaults to BASE_URL or official OpenAI.",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=4096,
        help="GPT output token budget.",
    )
    parser.add_argument(
        "--use-chat-completions",
        action="store_true",
        help="Use Chat Completions instead of the Responses API for GPT.",
    )
    parser.add_argument(
        "--batch",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="Use the OpenAI Batch API for GPT revalidation.",
    )
    parser.add_argument(
        "--batch-completion-window",
        type=str,
        default=DEFAULT_BATCH_COMPLETION_WINDOW,
        help="OpenAI Batch API completion window.",
    )
    parser.add_argument(
        "--batch-poll-interval",
        type=int,
        default=DEFAULT_BATCH_POLL_INTERVAL,
        help="Seconds between Batch API status checks.",
    )
    parser.add_argument(
        "--batch-job-dir",
        type=str,
        default=None,
        help="Directory for GPT Batch API request/output JSONL artifacts.",
    )
    parser.add_argument(
        "--batch-chunk-size",
        type=int,
        default=50,
        help=(
            "Maximum number of revalidation requests per Batch API job. "
            "Use <=0 to submit all pending requests as one batch."
        ),
    )

    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature.")
    parser.add_argument("--top-p", type=float, default=1.0, help="Nucleus sampling value.")
    args = parser.parse_args()
    args.backend = "gpt"
    return args


def model_label(args: argparse.Namespace) -> str:
    return args.model


def prompt_targets_from_payload(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    targets = payload.get("elicitation_targets")
    if not isinstance(targets, list):
        raise ValueError("Input payload must include an elicitation_targets list.")

    prompt_targets: List[Dict[str, Any]] = []
    for index, target in enumerate(targets, start=1):
        if not isinstance(target, dict):
            raise ValueError(f"Target #{index} must be a JSON object.")
        prompt_targets.append({field: target.get(field) for field in PROMPT_TARGET_FIELDS})
    return prompt_targets


def validate_model_results(
    parsed_results: List[Any],
    *,
    expected_targets: List[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    expected_target_ids = []
    for index, target in enumerate(expected_targets, start=1):
        target_id = target.get("target_id")
        if not isinstance(target_id, str) or not target_id.strip():
            raise ValueError(f"Target #{index} is missing a non-empty target_id.")
        expected_target_ids.append(target_id.strip())

    if len(expected_target_ids) != len(set(expected_target_ids)):
        raise ValueError("Input targets contain duplicate target_id values.")

    if len(parsed_results) != len(expected_target_ids):
        raise ValueError(
            "Model output count does not match input target count: "
            f"{len(parsed_results)} != {len(expected_target_ids)}"
        )

    expected_target_id_set = set(expected_target_ids)
    validations: Dict[str, Dict[str, Any]] = {}
    for index, result in enumerate(parsed_results, start=1):
        if not isinstance(result, dict):
            raise ValueError(f"Validation result #{index} must be a JSON object.")

        target_id = result.get("target_id")
        if not isinstance(target_id, str) or not target_id.strip():
            raise ValueError(f"Validation result #{index} is missing target_id.")
        target_id = target_id.strip()
        if target_id not in expected_target_id_set:
            raise ValueError(f"Unknown target_id in model output: {target_id}")
        if target_id in validations:
            raise ValueError(f"Duplicate target_id in model output: {target_id}")

        decision = result.get("decision")
        if not isinstance(decision, str):
            raise ValueError(f"Validation result for {target_id} is missing decision.")
        decision = decision.strip().upper()
        if decision not in {"KEEP", "DISCARD"}:
            raise ValueError(
                f"Validation result for {target_id} has invalid decision: {decision}"
            )

        reason = result.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"Validation result for {target_id} is missing reason.")
        reason = reason.strip()

        raw_is_essential = result.get("is_essential")
        if decision == "KEEP":
            if not isinstance(raw_is_essential, bool):
                raise ValueError(
                    f"KEEP validation for {target_id} must include boolean is_essential."
                )
            is_essential: Optional[bool] = raw_is_essential
            discard_type = None
        else:
            if raw_is_essential is not None:
                raise ValueError(
                    f"DISCARD validation for {target_id} must set is_essential to null."
                )
            is_essential = None
            discard_type = result.get("discard_type")
            if not isinstance(discard_type, str) or not discard_type.strip():
                raise ValueError(
                    f"DISCARD validation for {target_id} must include discard_type."
                )
            discard_type = discard_type.strip()
            if discard_type not in validation_utils.ALLOWED_DISCARD_TYPES:
                raise ValueError(
                    f"DISCARD validation for {target_id} has invalid discard_type: "
                    f"{discard_type}"
                )

        validations[target_id] = {
            "decision": decision,
            "is_essential": is_essential,
            "reason": reason,
            "discard_type": discard_type,
        }

    missing_target_ids = expected_target_id_set - set(validations.keys())
    if missing_target_ids:
        raise ValueError(
            "Missing target_id values in model output: "
            + ", ".join(sorted(missing_target_ids))
        )

    return validations


def validated_output_shape(path: Path) -> bool:
    if not validation_utils.validated_output_shape(path):
        return False
    try:
        obj = common.read_json(path)
    except Exception:
        return False

    targets = obj.get("elicitation_targets")
    if not isinstance(targets, list):
        return False
    for target in targets:
        if not isinstance(target, dict):
            return False
        target_validation = target.get("validation")
        if not isinstance(target_validation, dict):
            return False
        decision = target_validation.get("decision")
        is_essential = target_validation.get("is_essential")
        if decision == "KEEP" and not isinstance(is_essential, bool):
            return False
        if decision == "DISCARD" and is_essential is not None:
            return False
    return True


def build_valid_stats(elicitation_targets: List[Dict[str, Any]]) -> Dict[str, Any]:
    stats = validation_utils.build_valid_stats(elicitation_targets)
    essential_target_ids: List[str] = []
    essential_by_criterion: Dict[str, int] = {}

    for target in elicitation_targets:
        if not isinstance(target, dict):
            continue
        target_id = str(target.get("target_id"))
        criterion_id = validation_utils.criterion_id_from_target_id(target_id)
        target_validation = target.get("validation")
        if (
            isinstance(target_validation, dict)
            and target_validation.get("decision") == "KEEP"
            and target_validation.get("is_essential") is True
        ):
            essential_target_ids.append(target_id)
            essential_by_criterion[criterion_id] = (
                essential_by_criterion.get(criterion_id, 0) + 1
            )

    by_criterion = stats.get("by_criterion")
    if isinstance(by_criterion, dict):
        for criterion_id, criterion_stats in by_criterion.items():
            if isinstance(criterion_stats, dict):
                criterion_stats["essential_targets_cnt"] = essential_by_criterion.get(
                    criterion_id,
                    0,
                )

    essential_targets_cnt = len(essential_target_ids)
    return {
        "input_targets_cnt": stats["input_targets_cnt"],
        "kept_targets_cnt": stats["kept_targets_cnt"],
        "discarded_targets_cnt": stats["discarded_targets_cnt"],
        "essential_targets_cnt": essential_targets_cnt,
        "keep_target_ids": stats["keep_target_ids"],
        "discard_target_ids": stats["discard_target_ids"],
        "essential_target_ids": essential_target_ids,
        "discard_type_counts": stats["discard_type_counts"],
        "by_criterion": by_criterion,
        "by_decision": {
            "KEEP": stats["kept_targets_cnt"],
            "DISCARD": stats["discarded_targets_cnt"],
            ESSENTIAL_BY_DECISION_KEY: essential_targets_cnt,
        },
    }


def attach_validations(
    payload: Dict[str, Any],
    validations: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    return validation_utils.attach_validations(
        payload,
        validations,
        stats_builder=build_valid_stats,
    )


def validate_for_payload(
    *,
    payload: Dict[str, Any],
    template_text: str,
    backend: Any,
) -> Dict[str, Any]:
    prompt_targets = prompt_targets_from_payload(payload)
    prompt = common.render_prompt(
        template_text,
        task_query=str(payload.get("task", "")),
        elicitation_targets=prompt_targets,
    )
    raw_output = backend.generate(SYSTEM_PROMPT, prompt)
    parsed_results = common.try_parse_json_array(raw_output)
    if parsed_results is None:
        raise ValueError("Model output is not a valid JSON array.")

    validations = validate_model_results(
        parsed_results,
        expected_targets=prompt_targets,
    )
    return attach_validations(payload, validations)


def result_row(
    *,
    instance_id: Any,
    valid: bool,
    skipped: bool,
    output_path: Path,
    backend: str,
    model: str,
    target_count: Optional[int],
    kept_count: Optional[int],
    discarded_count: Optional[int],
    stage: Optional[str],
    error: Optional[str],
) -> Dict[str, Any]:
    return {
        "instance_id": instance_id,
        "valid": valid,
        "skipped": skipped,
        "output_path": str(output_path),
        "backend": backend,
        "model": model,
        "target_count": target_count,
        "kept_count": kept_count,
        "discarded_count": discarded_count,
        "stage": stage,
        "error": error,
    }


def prepare_pending_paths(
    *,
    input_paths: List[Path],
    output_dir: Path,
    args: argparse.Namespace,
) -> Tuple[List[Dict[str, Any]], List[Path]]:
    results: List[Dict[str, Any]] = []
    pending_paths: List[Path] = []
    model = model_label(args)
    for input_path in input_paths:
        output_path = output_dir / input_path.name
        instance_id = input_path.stem
        if output_path.exists() and not args.overwrite and validated_output_shape(output_path):
            results.append(
                result_row(
                    instance_id=instance_id,
                    valid=True,
                    skipped=True,
                    output_path=output_path,
                    backend=args.backend,
                    model=model,
                    target_count=None,
                    kept_count=None,
                    discarded_count=None,
                    stage=None,
                    error=None,
                )
            )
            print(f"Skipping instance_id={instance_id}: output already exists.")
            continue
        pending_paths.append(input_path)
    return results, pending_paths


def revalidate_sync(
    *,
    input_paths: List[Path],
    pending_paths: List[Path],
    template_text: str,
    output_dir: Path,
    backend: Any,
    args: argparse.Namespace,
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    model = model_label(args)
    total = len(input_paths)
    pending_path_set = set(pending_paths)
    for display_index, input_path in enumerate(input_paths, start=1):
        if input_path not in pending_path_set:
            continue

        instance_id = input_path.stem
        output_path = output_dir / input_path.name
        print(f"[{display_index}/{total}] revalidating elicitation targets for {instance_id}")
        try:
            payload = common.read_json(input_path)
            output_payload = validate_for_payload(
                payload=payload,
                template_text=template_text,
                backend=backend,
            )
            common.write_json(output_path, output_payload)
            valid_stats = output_payload["valid_stats"]
            results.append(
                result_row(
                    instance_id=output_payload.get("instance_id", instance_id),
                    valid=True,
                    skipped=False,
                    output_path=output_path,
                    backend=args.backend,
                    model=model,
                    target_count=valid_stats["input_targets_cnt"],
                    kept_count=valid_stats["kept_targets_cnt"],
                    discarded_count=valid_stats["discarded_targets_cnt"],
                    stage=None,
                    error=None,
                )
            )
        except Exception as exc:
            results.append(
                result_row(
                    instance_id=instance_id,
                    valid=False,
                    skipped=False,
                    output_path=output_path,
                    backend=args.backend,
                    model=model,
                    target_count=0,
                    kept_count=0,
                    discarded_count=0,
                    stage="revalidation",
                    error=str(exc),
                )
            )
            print(f"  failed: {common.clip(str(exc), 200)}")
    return results


def prepare_batch_records(
    *,
    input_paths: List[Path],
    pending_paths: List[Path],
    template_text: str,
    output_dir: Path,
    backend: OpenAIBackend,
    args: argparse.Namespace,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    records: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []
    model = model_label(args)
    total = len(input_paths)
    pending_path_set = set(pending_paths)
    for display_index, input_path in enumerate(input_paths, start=1):
        if input_path not in pending_path_set:
            continue

        instance_id = input_path.stem
        output_path = output_dir / input_path.name
        print(f"[{display_index}/{total}] preparing revalidation batch request {instance_id}")
        try:
            payload = common.read_json(input_path)
            prompt_targets = prompt_targets_from_payload(payload)
            prompt = common.render_prompt(
                template_text,
                task_query=str(payload.get("task", "")),
                elicitation_targets=prompt_targets,
            )
            custom_id = f"revalidation-{display_index}-{sanitize_custom_id(instance_id)}"
            records.append(
                {
                    "custom_id": custom_id,
                    "instance_id": instance_id,
                    "payload": payload,
                    "prompt_targets": prompt_targets,
                    "output_path": output_path,
                    "request": build_batch_request(
                        custom_id=custom_id,
                        backend=backend,
                        system_prompt=SYSTEM_PROMPT,
                        user_prompt=prompt,
                    ),
                }
            )
        except Exception as exc:
            failures.append(
                result_row(
                    instance_id=instance_id,
                    valid=False,
                    skipped=False,
                    output_path=output_path,
                    backend=args.backend,
                    model=model,
                    target_count=0,
                    kept_count=0,
                    discarded_count=0,
                    stage="revalidation_prompt",
                    error=str(exc),
                )
            )
            print(f"  failed to prepare request: {common.clip(str(exc), 200)}")
    return records, failures


def parse_batch_outputs(
    *,
    records: List[Dict[str, Any]],
    batch_results: Dict[str, Dict[str, Any]],
    args: argparse.Namespace,
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    model = model_label(args)
    for record in records:
        instance_id = record["instance_id"]
        batch_result = batch_results.get(record["custom_id"])
        try:
            if batch_result is None:
                raise ValueError("No revalidation batch result found for custom_id.")
            if not batch_result.get("ok"):
                raise ValueError(str(batch_result.get("error")))

            raw_output = str(batch_result["text"])
            parsed_results = common.try_parse_json_array(raw_output)
            if parsed_results is None:
                raise ValueError("Model output is not a valid JSON array.")
            validations = validate_model_results(
                parsed_results,
                expected_targets=record["prompt_targets"],
            )
            output_payload = attach_validations(record["payload"], validations)
            common.write_json(record["output_path"], output_payload)
            valid_stats = output_payload["valid_stats"]
            results.append(
                result_row(
                    instance_id=output_payload.get("instance_id", instance_id),
                    valid=True,
                    skipped=False,
                    output_path=record["output_path"],
                    backend=args.backend,
                    model=model,
                    target_count=valid_stats["input_targets_cnt"],
                    kept_count=valid_stats["kept_targets_cnt"],
                    discarded_count=valid_stats["discarded_targets_cnt"],
                    stage=None,
                    error=None,
                )
            )
        except Exception as exc:
            results.append(
                result_row(
                    instance_id=instance_id,
                    valid=False,
                    skipped=False,
                    output_path=record["output_path"],
                    backend=args.backend,
                    model=model,
                    target_count=0,
                    kept_count=0,
                    discarded_count=0,
                    stage="revalidation",
                    error=str(exc),
                )
            )
            print(f"  revalidation failed for {instance_id}: {common.clip(str(exc), 200)}")
    return results


def revalidate_gpt_batch(
    *,
    input_paths: List[Path],
    pending_paths: List[Path],
    template_text: str,
    output_dir: Path,
    backend: OpenAIBackend,
    args: argparse.Namespace,
) -> List[Dict[str, Any]]:
    if args.batch_job_dir:
        batch_dir = Path(args.batch_job_dir)
    else:
        batch_dir = output_dir / "_batch_gpt" / time.strftime("%Y%m%d-%H%M%S")
    batch_dir.mkdir(parents=True, exist_ok=True)
    print(f"Using OpenAI Batch API artifacts under: {batch_dir}")

    records, results = prepare_batch_records(
        input_paths=input_paths,
        pending_paths=pending_paths,
        template_text=template_text,
        output_dir=output_dir,
        backend=backend,
        args=args,
    )
    if not records:
        return results

    all_input_path = batch_dir / "revalidation_requests.jsonl"
    write_batch_requests(all_input_path, [record["request"] for record in records])

    chunk_size = args.batch_chunk_size
    if chunk_size <= 0 or chunk_size >= len(records):
        chunks = [(None, records)]
    else:
        chunks = [
            (chunk_index, records[start : start + chunk_size])
            for chunk_index, start in enumerate(range(0, len(records), chunk_size), start=1)
        ]

    total_chunks = len(chunks)
    for chunk_index, chunk_records in chunks:
        if chunk_index is None:
            input_path = all_input_path
            output_path = batch_dir / "revalidation_output.jsonl"
            error_path = batch_dir / "revalidation_errors.jsonl"
            stage = "revalidation"
        else:
            suffix = f"part{chunk_index:03d}"
            input_path = batch_dir / f"revalidation_requests_{suffix}.jsonl"
            output_path = batch_dir / f"revalidation_output_{suffix}.jsonl"
            error_path = batch_dir / f"revalidation_errors_{suffix}.jsonl"
            stage = f"revalidation_{suffix}"
            write_batch_requests(input_path, [record["request"] for record in chunk_records])

        for path in (output_path, error_path):
            if path.exists():
                path.unlink()

        if chunk_index is not None:
            print(
                f"Submitting revalidation batch chunk {chunk_index}/{total_chunks} "
                f"with {len(chunk_records)} requests."
            )

        submit_and_wait_batch(
            backend=backend,
            input_path=input_path,
            stage=stage,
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
            searched_paths = ", ".join(str(path) for path in (output_path, error_path))
            raise RuntimeError(
                f"No revalidation batch results were loaded from {searched_paths}. "
                "The Batch API run did not produce parseable output rows."
            )
        results.extend(
            parse_batch_outputs(
                records=chunk_records,
                batch_results=batch_results,
                args=args,
            )
        )
    return results


def main() -> None:
    args = parse_args()
    input_paths = common.select_paths(
        common.list_input_paths(args.input_dir),
        args.sample_k,
        shuffle=False,
        seed=42,
    )
    template_text = common.read_text(args.prompt)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    results, pending_paths = prepare_pending_paths(
        input_paths=input_paths,
        output_dir=output_dir,
        args=args,
    )

    if pending_paths:
        backend = OpenAIBackend(
            model=args.model,
            api_key=args.api_key,
            base_url=args.base_url,
            max_output_tokens=args.max_output_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            use_chat_completions=args.use_chat_completions,
        )
        if args.batch:
            results.extend(
                revalidate_gpt_batch(
                    input_paths=input_paths,
                    pending_paths=pending_paths,
                    template_text=template_text,
                    output_dir=output_dir,
                    backend=backend,
                    args=args,
                )
            )
        else:
            results.extend(
                revalidate_sync(
                    input_paths=input_paths,
                    pending_paths=pending_paths,
                    template_text=template_text,
                    output_dir=output_dir,
                    backend=backend,
                    args=args,
                )
            )

    summary_path = output_dir / "_revalidation_results.jsonl"
    common.write_jsonl(summary_path, results)
    print(f"Done. Revalidated outputs saved under: {output_dir}")
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
