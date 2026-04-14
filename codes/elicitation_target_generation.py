#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from jinja2 import Template


DEFAULT_INPUT = "/lustre/soojiny/User-DR/data/criteria150.jsonl"
DEFAULT_PROMPT = (
    "/lustre/soojiny/User-DR/prompts/0_elicitation_target_construction.jinja2"
)
DEFAULT_OUTPUT_DIR = "/lustre/soojiny/User-DR/data/elicitation_target"
DEFAULT_MODEL_PATH = "Qwen/Qwen2.5-32B-Instruct"

SYSTEM_PROMPT = (
    "You are a careful elicitation target construction assistant. "
    "Return ONLY one valid JSON array that matches the requested schema."
)

DIMENSION_ORDER = [
    "goal_alignment",
    "content_alignment",
    "presentation_fit",
    "actionability_practicality",
]

LLM_REQUIRED_FIELDS = [
    "target_id",
    "selection_reason",
    "elicitation_target",
    "question_seed",
    "answer_seed",
    "option_hints",
]


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def clip(text: str, n: int = 500) -> str:
    return text if len(text) <= n else text[:n] + " ..."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate elicitation targets from PDR-Bench criteria rows.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", type=str, default=DEFAULT_INPUT, help="Input JSONL.")
    parser.add_argument("--prompt", type=str, default=DEFAULT_PROMPT, help="Jinja2 prompt.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for {instance_id}.json outputs and the run summary.",
    )
    parser.add_argument("--model-path", type=str, default=DEFAULT_MODEL_PATH, help="HF model.")
    parser.add_argument(
        "--sample-k",
        type=int,
        default=5,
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
        help="Generation token budget.",
    )
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature.")
    parser.add_argument("--top-p", type=float, default=1.0, help="Nucleus sampling value.")
    return parser.parse_args()


class QwenBackend:
    def __init__(
        self,
        model_name_or_path: str,
        max_new_tokens: int = 4096,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "QwenBackend requires both torch and transformers to be installed "
                "in the current Python environment."
            ) from exc

        self.torch = torch
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype="auto",
            device_map="auto",
            trust_remote_code=True,
        )

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(prompt_text, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.temperature > 0,
            "top_p": self.top_p,
            "pad_token_id": self.tokenizer.eos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if self.temperature > 0:
            gen_kwargs["temperature"] = self.temperature

        with self.torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)

        input_len = inputs["input_ids"].shape[-1]
        gen_ids = outputs[0][input_len:]
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def select_rows(
    rows: List[Dict[str, Any]],
    sample_k: int,
    *,
    shuffle: bool,
    seed: int,
) -> List[Dict[str, Any]]:
    selected = list(rows)
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(selected)
    if sample_k < 0:
        return selected
    return selected[:sample_k]


def flatten_criteria(
    row: Dict[str, Any],
) -> Tuple[List[Dict[str, str]], Dict[str, Dict[str, Any]]]:
    prompt_items: List[Dict[str, str]] = []
    criterion_meta: Dict[str, Dict[str, Any]] = {}
    criterions = row.get("personalization_criterions") or {}

    for dimension in DIMENSION_ORDER:
        for item in criterions.get(dimension, []) or []:
            criterion_id = str(item.get("criterion_id", "")).strip()
            if not criterion_id:
                continue

            criterion = str(item.get("criterion", "")).strip()
            explanation = str(item.get("explanation", "")).strip()
            dimension_weight = float(item.get("dimension_weight", 0.0))
            criterion_weight = float(item.get("criterion_weight", 0.0))
            effective_weight = dimension_weight * criterion_weight

            prompt_items.append(
                {
                    "criterion_id": criterion_id,
                    "criterion": criterion,
                    "explanation": explanation,
                }
            )
            criterion_meta[criterion_id] = {
                "dimension": dimension,
                "dimension_weight": dimension_weight,
                "criterion_weight": criterion_weight,
                "effective_weight": effective_weight,
                "criterion": criterion,
                "explanation": explanation,
            }

    return prompt_items, criterion_meta


def render_prompt(
    template_text: str,
    *,
    task_query: str,
    rubric_items: List[Dict[str, str]],
) -> str:
    template = Template(template_text)
    return template.render(
        task_query=task_query,
        rubric_items_json=json.dumps(rubric_items, ensure_ascii=False, indent=2),
    )


def try_parse_json_array(text: str) -> Optional[List[Any]]:
    text = text.strip()
    if not text:
        return None

    for candidate in _json_candidates(text):
        try:
            parsed = json.loads(candidate)
        except Exception:
            continue
        if isinstance(parsed, list):
            return parsed
    return None


def _json_candidates(text: str) -> Iterable[str]:
    yield text

    fenced_matches = re.findall(
        r"```(?:json)?\s*(.*?)```",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    for fenced in fenced_matches:
        yield fenced.strip()

    first_array = text.find("[")
    last_array = text.rfind("]")
    if first_array != -1 and last_array != -1 and last_array > first_array:
        yield text[first_array : last_array + 1]


def criterion_id_from_target_id(target_id: str) -> str:
    match = re.match(r"^(.+)_\d+$", target_id)
    if not match:
        raise ValueError(f"Invalid target_id format: {target_id}")
    return match.group(1)


def validate_and_attach_metadata(
    targets: List[Any],
    *,
    criterion_meta: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    enriched_targets: List[Dict[str, Any]] = []

    for index, target in enumerate(targets, start=1):
        if not isinstance(target, dict):
            raise ValueError(f"Target #{index} must be a JSON object.")

        missing_fields = [field for field in LLM_REQUIRED_FIELDS if field not in target]
        if missing_fields:
            raise ValueError(f"Target #{index} is missing fields: {missing_fields}")

        for field in LLM_REQUIRED_FIELDS[:-1]:
            if not isinstance(target[field], str) or not target[field].strip():
                raise ValueError(
                    f"Target #{index} field {field!r} must be a non-empty string."
                )

        option_hints = target["option_hints"]
        if not isinstance(option_hints, list) or not option_hints:
            raise ValueError(f"Target #{index} option_hints must be a non-empty list.")
        if not all(isinstance(option, str) and option.strip() for option in option_hints):
            raise ValueError(
                f"Target #{index} option_hints must contain only non-empty strings."
            )

        target_id = target["target_id"].strip()
        criterion_id = criterion_id_from_target_id(target_id)
        if criterion_id not in criterion_meta:
            raise ValueError(
                f"Target #{index} target_id {target_id!r} maps to unknown criterion "
                f"{criterion_id!r}."
            )

        enriched_targets.append(
            {
                "target_id": target_id,
                "selection_reason": target["selection_reason"].strip(),
                "elicitation_target": target["elicitation_target"].strip(),
                "question_seed": target["question_seed"].strip(),
                "answer_seed": target["answer_seed"].strip(),
                "option_hints": [option.strip() for option in option_hints],
                "dimension_weight": criterion_meta[criterion_id]["dimension_weight"],
                "criterion_weight": criterion_meta[criterion_id]["criterion_weight"],
                "effective_weight": criterion_meta[criterion_id]["effective_weight"],
                "criterion": criterion_meta[criterion_id]["criterion"],
                "explanation": criterion_meta[criterion_id]["explanation"],
            }
        )

    return enriched_targets


def build_filtering_stats(
    *,
    criterion_meta: Dict[str, Dict[str, Any]],
    elicitation_targets: List[Dict[str, Any]],
) -> Dict[str, Any]:
    criterion_ids = list(criterion_meta.keys())
    targets_per_criterion = {criterion_id: 0 for criterion_id in criterion_ids}

    for target in elicitation_targets:
        criterion_id = criterion_id_from_target_id(target["target_id"])
        targets_per_criterion[criterion_id] += 1

    selected_criterion_ids = [
        criterion_id
        for criterion_id in criterion_ids
        if targets_per_criterion[criterion_id] > 0
    ]
    filtered_criterion_ids = [
        criterion_id
        for criterion_id in criterion_ids
        if targets_per_criterion[criterion_id] == 0
    ]

    by_dimension: Dict[str, Dict[str, Any]] = {}
    for dimension in DIMENSION_ORDER:
        dimension_criterion_ids = [
            criterion_id
            for criterion_id in criterion_ids
            if criterion_meta[criterion_id]["dimension"] == dimension
        ]
        criteria_cnt = len(dimension_criterion_ids)
        targets_cnt = sum(
            targets_per_criterion[criterion_id]
            for criterion_id in dimension_criterion_ids
        )
        selected_criteria_cnt = sum(
            1
            for criterion_id in dimension_criterion_ids
            if targets_per_criterion[criterion_id] > 0
        )
        filtered_criteria_cnt = criteria_cnt - selected_criteria_cnt
        by_dimension[dimension] = {
            "criteria_cnt": criteria_cnt,
            "selected_criteria_cnt": selected_criteria_cnt,
            "filtered_criteria_cnt": filtered_criteria_cnt,
            "targets_cnt": targets_cnt,
        }

    criteria_cnt = len(criterion_ids)
    selected_criteria_cnt = len(selected_criterion_ids)
    filtered_criteria_cnt = len(filtered_criterion_ids)
    targets_cnt = len(elicitation_targets)
    return {
        "personalized_criteria_cnt": criteria_cnt,
        "selected_criteria_cnt": selected_criteria_cnt,
        "filtered_criteria_cnt": filtered_criteria_cnt,
        "targets_cnt": targets_cnt,
        "selected_criterion_ids": selected_criterion_ids,
        "filtered_criterion_ids": filtered_criterion_ids,
        "targets_per_criterion": {
            criterion_id: targets_per_criterion[criterion_id]
            for criterion_id in selected_criterion_ids
        },
        "by_dimension": by_dimension,
    }


def build_output_payload(
    row: Dict[str, Any],
    elicitation_targets: List[Dict[str, Any]],
    criterion_meta: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    return {
        "instance_id": row.get("id"),
        "domain": row.get("domain"),
        "task_id": row.get("taskid"),
        "user_id": row.get("userid"),
        "task": row.get("task"),
        "targets_cnt": len(elicitation_targets),
        "filtering_stats": build_filtering_stats(
            criterion_meta=criterion_meta,
            elicitation_targets=elicitation_targets,
        ),
        "elicitation_targets": elicitation_targets,
    }


def strip_instance_level_target_fields(
    elicitation_targets: List[Any],
) -> List[Dict[str, Any]]:
    stripped_targets: List[Dict[str, Any]] = []
    for target in elicitation_targets:
        if not isinstance(target, dict):
            raise ValueError("Existing elicitation target must be a JSON object.")
        stripped_target = dict(target)
        stripped_target.pop("instance_id", None)
        stripped_target.pop("task_id", None)
        stripped_target.pop("user_id", None)
        stripped_targets.append(stripped_target)
    return stripped_targets


def is_current_output_shape(path: Path) -> bool:
    try:
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
    except Exception:
        return False
    return (
        isinstance(obj, dict)
        and isinstance(obj.get("elicitation_targets"), list)
        and isinstance(obj.get("filtering_stats"), dict)
    )


def try_upgrade_existing_output(path: Path, row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
    except Exception:
        return None

    if isinstance(obj, list):
        elicitation_targets = strip_instance_level_target_fields(obj)
    elif isinstance(obj, dict) and isinstance(obj.get("elicitation_targets"), list):
        elicitation_targets = strip_instance_level_target_fields(obj["elicitation_targets"])
    else:
        return None

    try:
        _, criterion_meta = flatten_criteria(row)
        return build_output_payload(row, elicitation_targets, criterion_meta)
    except Exception:
        return None


def generate_for_row(
    *,
    row: Dict[str, Any],
    template_text: str,
    backend: QwenBackend,
) -> Tuple[Dict[str, Any], str, str]:
    rubric_items, criterion_meta = flatten_criteria(row)
    if not rubric_items:
        raise ValueError(f"No rubric items found for instance_id={row.get('id')}")

    prompt = render_prompt(
        template_text,
        task_query=str(row.get("task", "")),
        rubric_items=rubric_items,
    )
    raw_output = backend.generate(SYSTEM_PROMPT, prompt)
    parsed_targets = try_parse_json_array(raw_output)
    if parsed_targets is None:
        raise ValueError("Model output is not a valid JSON array.")

    enriched_targets = validate_and_attach_metadata(
        parsed_targets,
        criterion_meta=criterion_meta,
    )
    return build_output_payload(row, enriched_targets, criterion_meta), prompt, raw_output


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.input)
    selected_rows = select_rows(
        rows,
        args.sample_k,
        shuffle=args.shuffle,
        seed=args.seed,
    )
    template_text = read_text(args.prompt)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, Any]] = []
    pending_rows: List[Tuple[int, Dict[str, Any]]] = []
    for index, row in enumerate(selected_rows, start=1):
        instance_id = row.get("id")
        output_path = output_dir / f"{instance_id}.json"
        if output_path.exists() and not args.overwrite:
            if is_current_output_shape(output_path):
                results.append(
                    {
                        "instance_id": instance_id,
                        "valid": True,
                        "skipped": True,
                        "upgraded": False,
                        "output_path": str(output_path),
                        "target_count": None,
                        "error": None,
                    }
                )
                print(f"Skipping instance_id={instance_id}: output already exists.")
                continue

            upgraded_payload = try_upgrade_existing_output(output_path, row)
            if upgraded_payload is not None:
                write_json(output_path, upgraded_payload)
                results.append(
                    {
                        "instance_id": instance_id,
                        "valid": True,
                        "skipped": True,
                        "upgraded": True,
                        "output_path": str(output_path),
                        "target_count": upgraded_payload["targets_cnt"],
                        "error": None,
                    }
                )
                print(f"Upgraded existing output for instance_id={instance_id}.")
                continue
        pending_rows.append((index, row))

    backend: Optional[QwenBackend] = None
    if pending_rows:
        backend = QwenBackend(
            model_name_or_path=args.model_path,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )

    total = len(selected_rows)
    for display_index, row in pending_rows:
        instance_id = row.get("id")
        output_path = output_dir / f"{instance_id}.json"
        print(f"[{display_index}/{total}] generating elicitation targets for {instance_id}")
        try:
            assert backend is not None
            output_payload, _prompt, _raw_output = generate_for_row(
                row=row,
                template_text=template_text,
                backend=backend,
            )
            write_json(output_path, output_payload)
            results.append(
                {
                    "instance_id": instance_id,
                    "valid": True,
                    "skipped": False,
                    "upgraded": False,
                    "output_path": str(output_path),
                    "target_count": output_payload["targets_cnt"],
                    "error": None,
                }
            )
        except Exception as exc:
            results.append(
                {
                    "instance_id": instance_id,
                    "valid": False,
                    "skipped": False,
                    "upgraded": False,
                    "output_path": str(output_path),
                    "target_count": 0,
                    "error": str(exc),
                }
            )
            print(f"  failed: {clip(str(exc), 200)}")

    summary_path = output_dir / "_generation_results.jsonl"
    write_jsonl(summary_path, results)
    print(f"Done. Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
