#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import elicitation_target_validation as validation
from elicitation_target_generation_validation_gpt import (
    DEFAULT_BATCH_COMPLETION_WINDOW,
    DEFAULT_BATCH_POLL_INTERVAL,
    OpenAIBackend,
    build_batch_request,
    read_batch_text_results,
    sanitize_custom_id,
    submit_and_wait_batch,
    write_batch_requests,
)


DEFAULT_INPUT_DIR = "/lustre/soojiny/User-DR/data/elicitation_target_valid_gpt"
DEFAULT_PROMPT = (
    "/lustre/soojiny/User-DR/prompts/1_elicitation_target_validation_alleviate.jinja2"
)
DEFAULT_OUTPUT_DIR = "/lustre/soojiny/User-DR/data/elicitation_target_valid_gpt_alleviate"
DEFAULT_GPT_MODEL = "gpt-5.4"
DEFAULT_QWEN_MODEL_PATH = "Qwen/Qwen2.5-32B-Instruct"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Revalidate existing elicitation target JSON files with the alleviate "
            "validation prompt."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--backend",
        choices=("gpt", "qwen"),
        required=True,
        help="Model backend to use for revalidation.",
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=DEFAULT_INPUT_DIR,
        help="Directory containing existing validated {instance_id}.json files.",
    )
    parser.add_argument("--prompt", type=str, default=DEFAULT_PROMPT, help="Jinja2 prompt.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for revalidated {instance_id}.json outputs and run summary.",
    )
    parser.add_argument(
        "--sample-k",
        type=int,
        default=-1,
        help="Number of files to process; use a negative value for all files.",
    )
    parser.add_argument("--shuffle", action="store_true", help="Shuffle files first.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for --shuffle.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate outputs that already exist.",
    )

    parser.add_argument("--model", type=str, default=DEFAULT_GPT_MODEL, help="GPT model.")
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

    parser.add_argument(
        "--model-path",
        type=str,
        default=DEFAULT_QWEN_MODEL_PATH,
        help="Qwen Hugging Face model name or local path.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=4096,
        help="Qwen generation token budget.",
    )
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature.")
    parser.add_argument("--top-p", type=float, default=1.0, help="Nucleus sampling value.")
    return parser.parse_args()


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


def model_label(args: argparse.Namespace) -> str:
    if args.backend == "qwen":
        return args.model_path
    return args.model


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
        if output_path.exists() and not args.overwrite and validation.validated_output_shape(output_path):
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
            payload = validation.read_json(input_path)
            output_payload = validation.validate_for_payload(
                payload=payload,
                template_text=template_text,
                backend=backend,
            )
            validation.write_json(output_path, output_payload)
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
            print(f"  failed: {validation.clip(str(exc), 200)}")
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
            payload = validation.read_json(input_path)
            prompt_targets = validation.prompt_targets_from_payload(payload)
            prompt = validation.render_prompt(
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
                        system_prompt=validation.SYSTEM_PROMPT,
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
            print(f"  failed to prepare request: {validation.clip(str(exc), 200)}")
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
            parsed_results = validation.try_parse_json_array(raw_output)
            if parsed_results is None:
                raise ValueError("Model output is not a valid JSON array.")
            validations = validation.validate_model_results(
                parsed_results,
                expected_targets=record["prompt_targets"],
            )
            output_payload = validation.attach_validations(record["payload"], validations)
            validation.write_json(record["output_path"], output_payload)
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
            print(f"  revalidation failed for {instance_id}: {validation.clip(str(exc), 200)}")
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
    input_paths = validation.select_paths(
        validation.list_input_paths(Path(args.input_dir)),
        args.sample_k,
        shuffle=args.shuffle,
        seed=args.seed,
    )
    template_text = validation.read_text(args.prompt)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results, pending_paths = prepare_pending_paths(
        input_paths=input_paths,
        output_dir=output_dir,
        args=args,
    )

    if pending_paths:
        if args.backend == "qwen":
            backend = validation.QwenBackend(
                model_name_or_path=args.model_path,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
            )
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
        else:
            backend = OpenAIBackend(
                model=args.model,
                api_key=None,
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
    validation.write_jsonl(summary_path, results)
    print(f"Done. Revalidated outputs saved under: {output_dir}")
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
