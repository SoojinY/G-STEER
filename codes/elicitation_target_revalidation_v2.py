#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Revalidate elicitation targets with the v2 relaxed validation prompt.

This entrypoint intentionally reuses the alleviate revalidation runner for
backend orchestration, batching, summaries, and file handling. The v2-specific
logic lives here: prompt fields include effective_weight, and model validation
outputs must include is_essential.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import elicitation_target_revalidation_alleviate as runner
import elicitation_target_validation as validation


DEFAULT_INPUT_DIR = "/lustre/soojiny/User-DR/data/elicitation_target_valid_gpt"
DEFAULT_PROMPT = "/lustre/soojiny/User-DR/prompts/1_elicitation_target_validation_v2.jinja2"
DEFAULT_OUTPUT_DIR = "/lustre/soojiny/User-DR/data/elicitation_target_valid_gpt_v2"
BASE_VALIDATED_OUTPUT_SHAPE = validation.validated_output_shape
BASE_BUILD_VALID_STATS = validation.build_valid_stats
ESSENTIAL_BY_DECISION_KEY = "IS_ESSENTIAL"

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
            if discard_type not in validation.ALLOWED_DISCARD_TYPES:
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
    if not BASE_VALIDATED_OUTPUT_SHAPE(path):
        return False
    try:
        with path.open("r", encoding="utf-8") as file:
            obj = json.load(file)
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
    stats = BASE_BUILD_VALID_STATS(elicitation_targets)
    essential_target_ids: List[str] = []
    essential_by_criterion: Dict[str, int] = {}

    for target in elicitation_targets:
        if not isinstance(target, dict):
            continue
        target_id = str(target.get("target_id"))
        criterion_id = validation.criterion_id_from_target_id(target_id)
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


def install_v2_validation_hooks() -> None:
    validation.PROMPT_TARGET_FIELDS = PROMPT_TARGET_FIELDS
    validation.prompt_targets_from_payload = prompt_targets_from_payload
    validation.validate_model_results = validate_model_results
    validation.validated_output_shape = validated_output_shape
    validation.build_valid_stats = build_valid_stats

    runner.DEFAULT_INPUT_DIR = DEFAULT_INPUT_DIR
    runner.DEFAULT_PROMPT = DEFAULT_PROMPT
    runner.DEFAULT_OUTPUT_DIR = DEFAULT_OUTPUT_DIR


def main() -> None:
    install_v2_validation_hooks()
    runner.main()


if __name__ == "__main__":
    main()
