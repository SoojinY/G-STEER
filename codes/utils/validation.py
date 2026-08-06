#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import copy
import json
import re
from pathlib import Path
from typing import Any, Dict, List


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


def criterion_id_from_target_id(target_id: str) -> str:
    match = re.match(r"^(.+)_\d+$", target_id)
    if not match:
        raise ValueError(f"Invalid target_id format: {target_id}")
    return match.group(1)


def validated_output_shape(path: Path) -> bool:
    try:
        with path.open("r", encoding="utf-8") as file:
            obj = json.load(file)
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
    *,
    stats_builder=build_valid_stats,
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
        target["validation"] = validations[target_id.strip()]

    output_payload["valid_stats"] = stats_builder(targets)
    return normalize_validated_output(output_payload)

