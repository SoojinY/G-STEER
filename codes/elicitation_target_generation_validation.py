#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import elicitation_target_generation as generation
import elicitation_target_validation as validation


DEFAULT_INPUT = "/lustre/soojiny/User-DR/data/criteria150.jsonl"
DEFAULT_GENERATION_PROMPT = (
    "/lustre/soojiny/User-DR/prompts/0_elicitation_target_construction.jinja2"
)
DEFAULT_VALIDATION_PROMPT = (
    "/lustre/soojiny/User-DR/prompts/1_elicitation_target_validation.jinja2"
)
DEFAULT_OUTPUT_DIR = "/lustre/soojiny/User-DR/data/elicitation_target_valid"
DEFAULT_MODEL_PATH = "Qwen/Qwen2.5-32B-Instruct"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate elicitation targets and immediately validate them, writing only "
            "the final validated outputs."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", type=str, default=DEFAULT_INPUT, help="Input JSONL.")
    parser.add_argument(
        "--generation-prompt",
        type=str,
        default=DEFAULT_GENERATION_PROMPT,
        help="Jinja2 prompt for elicitation target generation.",
    )
    parser.add_argument(
        "--validation-prompt",
        type=str,
        default=DEFAULT_VALIDATION_PROMPT,
        help="Jinja2 prompt for elicitation target validation.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for final validated {instance_id}.json outputs and run summary.",
    )
    parser.add_argument("--model-path", type=str, default=DEFAULT_MODEL_PATH, help="HF model.")
    parser.add_argument(
        "--sample-k",
        type=int,
        default=-1,
        help="Number of rows to process; use a negative value for all rows.",
    )
    parser.add_argument(
        "--shuffle",
        action="store_true",
        help="Shuffle rows before taking --sample-k.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for --shuffle.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate outputs that already exist.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=4096,
        help="Generation token budget for both generation and validation calls.",
    )
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature.")
    parser.add_argument("--top-p", type=float, default=1.0, help="Nucleus sampling value.")
    return parser.parse_args()


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def validated_output_shape(path: Path) -> bool:
    return validation.validated_output_shape(path)


def generate_and_validate_for_row(
    *,
    row: Dict[str, Any],
    generation_template_text: str,
    validation_template_text: str,
    backend: generation.QwenBackend,
) -> Dict[str, Any]:
    generated_payload, _generation_prompt, _generation_raw_output = generation.generate_for_row(
        row=row,
        template_text=generation_template_text,
        backend=backend,
    )
    return validation.validate_for_payload(
        payload=generated_payload,
        template_text=validation_template_text,
        backend=backend,
    )


def result_row(
    *,
    instance_id: Any,
    valid: bool,
    skipped: bool,
    output_path: Path,
    stage: Optional[str],
    target_count: Optional[int],
    kept_count: Optional[int],
    discarded_count: Optional[int],
    error: Optional[str],
) -> Dict[str, Any]:
    return {
        "instance_id": instance_id,
        "valid": valid,
        "skipped": skipped,
        "output_path": str(output_path),
        "stage": stage,
        "target_count": target_count,
        "kept_count": kept_count,
        "discarded_count": discarded_count,
        "error": error,
    }


def main() -> None:
    args = parse_args()
    rows = generation.read_jsonl(args.input)
    selected_rows = generation.select_rows(
        rows,
        args.sample_k,
        shuffle=args.shuffle,
        seed=args.seed,
    )
    generation_template_text = generation.read_text(args.generation_prompt)
    validation_template_text = generation.read_text(args.validation_prompt)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, Any]] = []
    pending_rows: List[Tuple[int, Dict[str, Any]]] = []
    for index, row in enumerate(selected_rows, start=1):
        instance_id = row.get("id")
        output_path = output_dir / f"{instance_id}.json"
        if output_path.exists() and not args.overwrite and validated_output_shape(output_path):
            results.append(
                result_row(
                    instance_id=instance_id,
                    valid=True,
                    skipped=True,
                    output_path=output_path,
                    stage=None,
                    target_count=None,
                    kept_count=None,
                    discarded_count=None,
                    error=None,
                )
            )
            print(f"Skipping instance_id={instance_id}: validated output already exists.")
            continue
        pending_rows.append((index, row))

    backend: Optional[generation.QwenBackend] = None
    if pending_rows:
        backend = generation.QwenBackend(
            model_name_or_path=args.model_path,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )

    total = len(selected_rows)
    for display_index, row in pending_rows:
        instance_id = row.get("id")
        output_path = output_dir / f"{instance_id}.json"
        print(f"[{display_index}/{total}] generating and validating {instance_id}")
        try:
            assert backend is not None
            output_payload = generate_and_validate_for_row(
                row=row,
                generation_template_text=generation_template_text,
                validation_template_text=validation_template_text,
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
                    stage=None,
                    target_count=valid_stats["input_targets_cnt"],
                    kept_count=valid_stats["kept_targets_cnt"],
                    discarded_count=valid_stats["discarded_targets_cnt"],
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
                    stage="generation_or_validation",
                    target_count=0,
                    kept_count=0,
                    discarded_count=0,
                    error=str(exc),
                )
            )
            print(f"  failed: {generation.clip(str(exc), 200)}")

    summary_path = output_dir / "_generation_validation_results.jsonl"
    write_jsonl(summary_path, results)
    print(f"Done. Final validated outputs saved under: {output_dir}")
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
