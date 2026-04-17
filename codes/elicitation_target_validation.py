#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import copy
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from jinja2 import Template


DEFAULT_INPUT_DIR = "/lustre/soojiny/User-DR/data/elicitation_target"
DEFAULT_PROMPT = "/lustre/soojiny/User-DR/prompts/1_elicitation_target_validation.jinja2"
DEFAULT_OUTPUT_DIR = "/lustre/soojiny/User-DR/data/elicitation_target_valid"
DEFAULT_MODEL_PATH = "Qwen/Qwen2.5-32B-Instruct"

SYSTEM_PROMPT = (
    "You are a careful elicitation target validation assistant. "
    "Return ONLY one valid JSON array that matches the requested schema."
)

ALLOWED_DISCARD_TYPES = {
    "topic_emphasis_only",
    "formatting_preference",
    "implementation_detail_only",
    "workflow_preference",
    "concern_probing_only",
    "knowledge_probing_only",
    "rubric_paraphrase_only",
    "over_decomposed_subaspect",
    "no_real_branching_effect",
    "already_grounded",
}

VALIDATED_OUTPUT_FIELDS = [
    "instance_id",
    "domain",
    "task_id",
    "user_id",
    "task",
    "elicitation_targets",
    "filtering_stats",
    "valid_stats",
]

VALIDATED_TARGET_FIELDS = [
    "target_id",
    "dimension_weight",
    "criterion_weight",
    "effective_weight",
    "criterion",
    "explanation",
    "selection_reason",
    "elicitation_target",
    "question_seed",
    "answer_seed",
    "option_hints",
    "validation",
]

PROMPT_TARGET_FIELDS = [
    "target_id",
    "criterion",
    "explanation",
    "elicitation_target",
    "question_seed",
    "answer_seed",
    "option_hints",
    "selection_reason",
]


def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def read_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, dict):
        raise ValueError(f"Input file must contain a JSON object: {path}")
    return obj


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def validated_output_shape(path: Path) -> bool:
    try:
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
    except Exception:
        return False

    if not isinstance(obj, dict):
        return False
    if list(obj.keys()) != VALIDATED_OUTPUT_FIELDS:
        return False
    targets = obj.get("elicitation_targets")
    if not isinstance(targets, list) or not isinstance(obj.get("valid_stats"), dict):
        return False
    return all(validated_target_shape(target) for target in targets)


def validated_target_shape(target: Any) -> bool:
    return (
        isinstance(target, dict)
        and list(target.keys()) == VALIDATED_TARGET_FIELDS
        and isinstance(target.get("validation"), dict)
    )


def clip(text: str, n: int = 500) -> str:
    return text if len(text) <= n else text[:n] + " ..."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate elicitation targets and attach validation decisions.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=DEFAULT_INPUT_DIR,
        help="Directory containing source {instance_id}.json files.",
    )
    parser.add_argument("--prompt", type=str, default=DEFAULT_PROMPT, help="Jinja2 prompt.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for validated {instance_id}.json outputs and run summary.",
    )
    parser.add_argument("--model-path", type=str, default=DEFAULT_MODEL_PATH, help="HF model.")
    parser.add_argument(
        "--sample-k",
        type=int,
        default=-1,
        help="Number of files to process; use a negative value for all files.",
    )
    parser.add_argument(
        "--shuffle",
        action="store_true",
        help="Shuffle files before taking --sample-k.",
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


def list_input_paths(input_dir: Path) -> List[Path]:
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    paths = [
        path
        for path in input_dir.glob("*.json")
        if path.is_file() and not path.name.startswith("_")
    ]
    return sorted(paths, key=input_sort_key)


def input_sort_key(path: Path) -> Any:
    stem = path.stem
    if stem.isdigit():
        return (0, int(stem))
    return (1, stem)


def select_paths(
    paths: List[Path],
    sample_k: int,
    *,
    shuffle: bool,
    seed: int,
) -> List[Path]:
    selected = list(paths)
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(selected)
    if sample_k < 0:
        return selected
    return selected[:sample_k]


def render_prompt(
    template_text: str,
    *,
    task_query: str,
    elicitation_targets: List[Dict[str, Any]],
) -> str:
    template = Template(template_text)
    return template.render(
        task_query=task_query,
        elicitation_targets_json=json.dumps(
            elicitation_targets,
            ensure_ascii=False,
            indent=2,
        ),
    )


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

        discard_type = result.get("discard_type")
        if decision == "KEEP":
            discard_type = None
        else:
            if not isinstance(discard_type, str) or not discard_type.strip():
                raise ValueError(
                    f"DISCARD validation for {target_id} must include discard_type."
                )
            discard_type = discard_type.strip()
            if discard_type not in ALLOWED_DISCARD_TYPES:
                raise ValueError(
                    f"DISCARD validation for {target_id} has invalid discard_type: "
                    f"{discard_type}"
                )

        validations[target_id] = {
            "decision": decision,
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


def build_valid_stats(elicitation_targets: List[Dict[str, Any]]) -> Dict[str, Any]:
    keep_target_ids: List[str] = []
    discard_target_ids: List[str] = []
    discard_type_counts: Dict[str, int] = {}
    by_criterion: Dict[str, Dict[str, int]] = {}

    for target in elicitation_targets:
        target_id = str(target["target_id"])
        criterion_id = criterion_id_from_target_id(target_id)
        by_criterion.setdefault(
            criterion_id,
            {"kept_targets_cnt": 0, "discarded_targets_cnt": 0},
        )

        validation = target.get("validation")
        if not isinstance(validation, dict):
            raise ValueError(f"Target {target_id} is missing validation.")
        decision = validation.get("decision")

        if decision == "KEEP":
            keep_target_ids.append(target_id)
            by_criterion[criterion_id]["kept_targets_cnt"] += 1
        elif decision == "DISCARD":
            discard_target_ids.append(target_id)
            by_criterion[criterion_id]["discarded_targets_cnt"] += 1
            discard_type = validation.get("discard_type")
            if not isinstance(discard_type, str) or not discard_type:
                raise ValueError(f"DISCARD target {target_id} is missing discard_type.")
            discard_type_counts[discard_type] = discard_type_counts.get(discard_type, 0) + 1
        else:
            raise ValueError(f"Target {target_id} has invalid validation decision.")

    kept_targets_cnt = len(keep_target_ids)
    discarded_targets_cnt = len(discard_target_ids)
    return {
        "input_targets_cnt": len(elicitation_targets),
        "kept_targets_cnt": kept_targets_cnt,
        "discarded_targets_cnt": discarded_targets_cnt,
        "keep_target_ids": keep_target_ids,
        "discard_target_ids": discard_target_ids,
        "discard_type_counts": discard_type_counts,
        "by_criterion": by_criterion,
        "by_decision": {
            "KEEP": kept_targets_cnt,
            "DISCARD": discarded_targets_cnt,
        },
    }


def normalize_validated_target(target: Dict[str, Any]) -> Dict[str, Any]:
    return {field: target.get(field) for field in VALIDATED_TARGET_FIELDS}


def normalize_validated_output(payload: Dict[str, Any]) -> Dict[str, Any]:
    output = {field: payload.get(field) for field in VALIDATED_OUTPUT_FIELDS}
    targets = output.get("elicitation_targets")
    if isinstance(targets, list):
        output["elicitation_targets"] = [
            normalize_validated_target(target) if isinstance(target, dict) else target
            for target in targets
        ]
    return output


def attach_validations(
    payload: Dict[str, Any],
    validations: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    output_payload = copy.deepcopy(payload)
    targets = output_payload.get("elicitation_targets")
    if not isinstance(targets, list):
        raise ValueError("Input payload must include an elicitation_targets list.")

    for index, target in enumerate(targets, start=1):
        if not isinstance(target, dict):
            raise ValueError(f"Target #{index} must be a JSON object.")
        target_id = target.get("target_id")
        if not isinstance(target_id, str) or not target_id.strip():
            raise ValueError(f"Target #{index} is missing target_id.")
        target_id = target_id.strip()
        target["validation"] = validations[target_id]

    output_payload["valid_stats"] = build_valid_stats(targets)
    return normalize_validated_output(output_payload)


def validate_for_payload(
    *,
    payload: Dict[str, Any],
    template_text: str,
    backend: QwenBackend,
) -> Dict[str, Any]:
    prompt_targets = prompt_targets_from_payload(payload)
    prompt = render_prompt(
        template_text,
        task_query=str(payload.get("task", "")),
        elicitation_targets=prompt_targets,
    )
    raw_output = backend.generate(SYSTEM_PROMPT, prompt)
    parsed_results = try_parse_json_array(raw_output)
    if parsed_results is None:
        raise ValueError("Model output is not a valid JSON array.")

    validations = validate_model_results(
        parsed_results,
        expected_targets=prompt_targets,
    )
    return attach_validations(payload, validations)


def main() -> None:
    args = parse_args()
    input_paths = select_paths(
        list_input_paths(Path(args.input_dir)),
        args.sample_k,
        shuffle=args.shuffle,
        seed=args.seed,
    )
    template_text = read_text(args.prompt)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, Any]] = []
    pending_paths: List[Path] = []
    for input_path in input_paths:
        output_path = output_dir / input_path.name
        instance_id = input_path.stem
        if output_path.exists() and not args.overwrite and validated_output_shape(output_path):
            results.append(
                {
                    "instance_id": instance_id,
                    "valid": True,
                    "skipped": True,
                    "output_path": str(output_path),
                    "target_count": None,
                    "kept_count": None,
                    "discarded_count": None,
                    "error": None,
                }
            )
            print(f"Skipping instance_id={instance_id}: output already exists.")
            continue
        pending_paths.append(input_path)

    backend: Optional[QwenBackend] = None
    if pending_paths:
        backend = QwenBackend(
            model_name_or_path=args.model_path,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )

    total = len(input_paths)
    for display_index, input_path in enumerate(input_paths, start=1):
        if input_path not in pending_paths:
            continue

        instance_id = input_path.stem
        output_path = output_dir / input_path.name
        print(f"[{display_index}/{total}] validating elicitation targets for {instance_id}")
        try:
            assert backend is not None
            payload = read_json(input_path)
            output_payload = validate_for_payload(
                payload=payload,
                template_text=template_text,
                backend=backend,
            )
            write_json(output_path, output_payload)
            valid_stats = output_payload["valid_stats"]
            results.append(
                {
                    "instance_id": output_payload.get("instance_id", instance_id),
                    "valid": True,
                    "skipped": False,
                    "output_path": str(output_path),
                    "target_count": valid_stats["input_targets_cnt"],
                    "kept_count": valid_stats["kept_targets_cnt"],
                    "discarded_count": valid_stats["discarded_targets_cnt"],
                    "error": None,
                }
            )
        except Exception as exc:
            results.append(
                {
                    "instance_id": instance_id,
                    "valid": False,
                    "skipped": False,
                    "output_path": str(output_path),
                    "target_count": 0,
                    "kept_count": 0,
                    "discarded_count": 0,
                    "error": str(exc),
                }
            )
            print(f"  failed: {clip(str(exc), 200)}")

    summary_path = output_dir / "_validation_results.jsonl"
    write_jsonl(summary_path, results)
    print(f"Done. Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
