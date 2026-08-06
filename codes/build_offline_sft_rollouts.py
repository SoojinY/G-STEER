#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import builtins
import fcntl
import hashlib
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


RUN_ID = os.environ.get("SFT_ROLLOUT_RUN_ID") or os.environ.get("SLURM_JOB_ID") or uuid.uuid4().hex[:12]
SLURM_JOB_ID = os.environ.get("SLURM_JOB_ID")

PROJECT_ROOT = package_root()
DEFAULT_TRAJECTORY_DIR = PROJECT_ROOT / "data/intent_elicitation_trajectories"
DEFAULT_TARGET_DIR = PROJECT_ROOT / "data/elicitation_targets_valid"
DEFAULT_RENDERING_FILE = (
    PROJECT_ROOT / "data/offline_target_renderings/valid_target_renderings.jsonl"
)
DEFAULT_REASONING_PROMPT = PROJECT_ROOT / "prompts/3-2_offline_train_data_reasoning.jinja2"
DEFAULT_STOP_PROMPT = PROJECT_ROOT / "prompts/3-3_offline_train_data_stop.jinja2"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data/offline_sft_rollouts"
DEFAULT_QWEN_MODEL_PATH = "Qwen/Qwen3-32B"
DEFAULT_MAX_NEW_TOKENS = 1024

SYSTEM_PROMPT = (
    "You are a careful proactive clarification SFT data assistant. "
    "Return only the requested output and no extra explanation."
)

RENDERING_FIELDS = {
    "slot",
    "purpose",
    "canonical_value",
    "ask_question",
    "retrieval_phrase",
}

RecordKey = Tuple[int, int]
write_json_atomic = common.write_json_atomic
write_jsonl_atomic = common.write_jsonl_atomic


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build stepwise SFT rollout JSONL files by combining trajectory scaffolds, "
            "validated slot renderings, and Qwen-generated reasoning."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--trajectory-dir", type=str, default=DEFAULT_TRAJECTORY_DIR)
    parser.add_argument("--target-dir", type=str, default=DEFAULT_TARGET_DIR)
    parser.add_argument("--rendering-file", type=str, default=DEFAULT_RENDERING_FILE)
    parser.add_argument("--reasoning-prompt", type=str, default=DEFAULT_REASONING_PROMPT)
    parser.add_argument("--stop-prompt", type=str, default=DEFAULT_STOP_PROMPT)
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--sample-k", type=int, default=-1)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--instance-id", action="append", default=[])
    parser.add_argument(
        "--instance-ids",
        type=str,
        default="",
        help="Comma-separated instance ids to process, e.g. 2,24,37.",
    )
    parser.add_argument(
        "--min-instance-id",
        type=int,
        default=None,
        help="Only process numeric instance ids greater than or equal to this value.",
    )
    parser.add_argument("--path-id", type=int, action="append", default=[])
    parser.add_argument("--scenario-id", type=int, action="append", default=[])
    parser.add_argument(
        "--max-records",
        type=int,
        default=-1,
        help="Maximum pending path/scenario records to generate after filtering.",
    )
    parser.add_argument("--model-path", type=str, default=DEFAULT_QWEN_MODEL_PATH)
    parser.add_argument("--model-cache-dir", type=str, default=None)
    parser.add_argument("--device-map", type=str, default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-retries", type=int, default=2)
    return parser.parse_args()


def canonical_id(value: Any) -> str:
    return str(value).strip()


def requested_instance_ids(args: argparse.Namespace) -> Set[str]:
    requested = {canonical_id(value) for value in args.instance_id if canonical_id(value)}
    for value in args.instance_ids.split(","):
        value = canonical_id(value)
        if value:
            requested.add(value)
    return requested


def selected_trajectory_paths(
    *,
    args: argparse.Namespace,
    rendering_by_instance: Dict[str, Dict[str, Any]],
) -> Tuple[List[Path], List[Path]]:
    trajectory_paths = common.list_input_paths(Path(args.trajectory_dir))
    requested_ids = requested_instance_ids(args)
    selected: List[Path] = []
    missing_rendering: List[Path] = []

    for path in trajectory_paths:
        instance_label = canonical_id(path.stem)
        if requested_ids and instance_label not in requested_ids:
            continue
        if args.min_instance_id is not None:
            if not instance_label.isdigit() or int(instance_label) < args.min_instance_id:
                continue
        if instance_label not in rendering_by_instance:
            missing_rendering.append(path)
            continue
        selected.append(path)

    selected = common.select_paths(
        selected,
        args.sample_k,
        shuffle=args.shuffle,
        seed=args.seed,
    )
    return selected, missing_rendering


def read_jsonl_rows(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL row {path}:{line_number}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Invalid JSONL row {path}:{line_number}: row is not an object")
            rows.append(obj)
    return rows


def validate_rendering_map(renderings: Any, *, instance_id: str) -> Dict[str, Dict[str, str]]:
    if not isinstance(renderings, dict):
        raise ValueError(f"Rendering row for instance_id={instance_id} must contain an object.")
    validated: Dict[str, Dict[str, str]] = {}
    for raw_target_id, value in renderings.items():
        target_id = canonical_id(raw_target_id)
        if not target_id:
            continue
        if not isinstance(value, dict):
            raise ValueError(f"Rendering {instance_id}/{target_id} must be an object.")
        actual = set(value)
        if actual != RENDERING_FIELDS:
            raise ValueError(
                f"Rendering {instance_id}/{target_id} fields mismatch; "
                f"missing={sorted(RENDERING_FIELDS - actual)}, "
                f"extra={sorted(actual - RENDERING_FIELDS)}."
            )
        cleaned: Dict[str, str] = {}
        for field in sorted(RENDERING_FIELDS):
            field_value = value.get(field)
            if not isinstance(field_value, str) or not field_value.strip():
                raise ValueError(
                    f"Rendering {instance_id}/{target_id} field {field!r} must be non-empty."
                )
            cleaned[field] = field_value.strip()
        validated[target_id] = cleaned
    return validated


def stringify_seed(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if value is None:
        return ""
    return json.dumps(value, ensure_ascii=False)


def load_target_answer_seeds(path: Path) -> Dict[str, str]:
    payload = common.read_json(path)
    raw_targets = require_list(payload.get("elicitation_targets"), f"{path} is missing elicitation_targets.")
    answer_seeds: Dict[str, str] = {}
    for target_index, raw_target in enumerate(raw_targets, start=1):
        target = require_dict(raw_target, f"{path} elicitation target #{target_index} must be an object.")
        target_id = canonical_id(target.get("target_id"))
        if not target_id:
            raise ValueError(f"{path} elicitation target #{target_index} is missing target_id.")
        answer_seed = stringify_seed(target.get("answer_seed"))
        if not answer_seed:
            raise ValueError(f"{path} target {target_id} is missing answer_seed.")
        answer_seeds[target_id] = answer_seed
    return answer_seeds


def load_renderings(path: Path) -> Dict[str, Dict[str, Any]]:
    rendering_by_instance: Dict[str, Dict[str, Any]] = {}
    for row in read_jsonl_rows(path):
        instance_label = canonical_id(row.get("instance_id"))
        if not instance_label:
            raise ValueError(f"Rendering row is missing instance_id in {path}.")
        task = row.get("task")
        if not isinstance(task, str) or not task.strip():
            raise ValueError(f"Rendering row for instance_id={instance_label} is missing task.")
        rendering_by_instance[instance_label] = {
            "instance_id": row.get("instance_id"),
            "domain": row.get("domain"),
            "task_id": row.get("task_id"),
            "user_id": row.get("user_id"),
            "task": task.strip(),
            "valid_target_renderings": validate_rendering_map(
                row.get("valid_target_renderings"),
                instance_id=instance_label,
            ),
        }
    return rendering_by_instance


def row_key(row: Dict[str, Any]) -> Optional[RecordKey]:
    try:
        return int(row["path_id"]), int(row["scenario_id"])
    except Exception:
        return None


def read_existing_rows(path: Path, *, skip_invalid: bool = False) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("row is not an object")
                validate_saved_row(row)
            except Exception as exc:
                message = f"Invalid existing row {path}:{line_number}: {exc}"
                if skip_invalid:
                    print(f"Warning: {message}; dropping because --overwrite is set.")
                    continue
                raise ValueError(f"{message}. Rerun with --overwrite to replace it.") from exc
            rows.append(row)
    return rows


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


def append_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with locked_output_path(path):
        with open(path, "a", encoding="utf-8") as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")


def require_dict(value: Any, message: str) -> Dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(message)
    return value


def require_list(value: Any, message: str) -> List[Any]:
    if not isinstance(value, list):
        raise ValueError(message)
    return value


def plan_target_ids(plan: Dict[str, Any], field: str, *, step_index: int) -> List[str]:
    raw_values = require_list(
        plan.get(field),
        f"Step #{step_index} action.plan.{field} must be a list.",
    )
    target_ids: List[str] = []
    for raw_value in raw_values:
        target_id = canonical_id(raw_value)
        if not target_id:
            raise ValueError(f"Step #{step_index} action.plan.{field} contains an empty id.")
        target_ids.append(target_id)
    return target_ids


def step_state(step: Dict[str, Any], *, step_index: int) -> Dict[str, Any]:
    return require_dict(step.get("state"), f"Step #{step_index} is missing state object.")


def step_action(step: Dict[str, Any], *, step_index: int) -> Dict[str, Any]:
    return require_dict(step.get("action"), f"Step #{step_index} is missing action object.")


def step_plan(step: Dict[str, Any], *, step_index: int) -> Dict[str, Any]:
    action = step_action(step, step_index=step_index)
    return require_dict(action.get("plan"), f"Step #{step_index} is missing action.plan object.")


def step_execute(step: Dict[str, Any], *, step_index: int) -> Dict[str, Any]:
    action = step_action(step, step_index=step_index)
    return require_dict(action.get("execute"), f"Step #{step_index} is missing action.execute object.")


def execute_type_for_step(step: Dict[str, Any], *, step_index: int) -> str:
    execute = step_execute(step, step_index=step_index)
    execute_type = execute.get("type")
    if not isinstance(execute_type, str) or not execute_type.strip():
        raise ValueError(f"Step #{step_index} is missing execute.type.")
    execute_type = execute_type.strip()
    if execute_type not in {"RETRIEVE", "ASK", "STOP"}:
        raise ValueError(f"Step #{step_index} has unsupported execute.type={execute_type!r}.")
    return execute_type


def execute_target_ids_for_step(step: Dict[str, Any], *, step_index: int) -> List[str]:
    execute = step_execute(step, step_index=step_index)
    raw_values = require_list(
        execute.get("target_ids"),
        f"Step #{step_index} execute.target_ids must be a list.",
    )
    target_ids: List[str] = []
    for raw_value in raw_values:
        target_id = canonical_id(raw_value)
        if not target_id:
            raise ValueError(f"Step #{step_index} execute.target_ids contains an empty id.")
        target_ids.append(target_id)
    return target_ids


def target_id_list(raw_values: Any, *, label: str) -> List[str]:
    values = require_list(raw_values, f"{label} must be a list.")
    target_ids: List[str] = []
    seen: Set[str] = set()
    for index, raw_value in enumerate(values, start=1):
        target_id = canonical_id(raw_value)
        if not target_id:
            raise ValueError(f"{label}[{index}] is empty.")
        if target_id in seen:
            raise ValueError(f"{label} contains duplicate target id {target_id}.")
        seen.add(target_id)
        target_ids.append(target_id)
    return target_ids


def slot_id_map_for_path(path_target_ids: Sequence[str]) -> Dict[str, str]:
    return {
        target_id: f"s_{index:02d}"
        for index, target_id in enumerate(path_target_ids, start=1)
    }


def slot_ids_for_targets(
    target_ids: Sequence[str],
    *,
    slot_id_by_target: Dict[str, str],
    step_index: int,
) -> List[str]:
    slot_ids: List[str] = []
    for target_id in target_ids:
        slot_id = slot_id_by_target.get(target_id)
        if slot_id is None:
            raise ValueError(f"Step #{step_index} target {target_id} is missing local slot id.")
        slot_ids.append(slot_id)
    return slot_ids


def current_target_slots_from_state(state: Dict[str, Any], *, step_index: int) -> List[Dict[str, Any]]:
    raw_slots = require_list(
        state.get("current_target_slots"),
        f"Step #{step_index} state.current_target_slots must be a list.",
    )
    slots: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for slot_index, raw_slot in enumerate(raw_slots, start=1):
        slot = require_dict(
            raw_slot,
            f"Step #{step_index} current_target_slots[{slot_index}] must be an object.",
        )
        target_id = canonical_id(slot.get("target_id"))
        if not target_id:
            raise ValueError(f"Step #{step_index} current slot #{slot_index} is missing target_id.")
        if target_id in seen:
            raise ValueError(f"Step #{step_index} has duplicate current target_id={target_id}.")
        seen.add(target_id)
        state_value = slot.get("state")
        if state_value not in {"covered", "uncovered"}:
            raise ValueError(f"Step #{step_index} slot {target_id} has invalid state={state_value!r}.")
        source = slot.get("source")
        if source is not None and not isinstance(source, str):
            raise ValueError(f"Step #{step_index} slot {target_id} has invalid source.")
        slots.append(
            {
                "target_id": target_id,
                "state": state_value,
                "source": source,
            }
        )
    return slots


def state_target_ids(state: Dict[str, Any], field: str, *, step_index: int) -> Set[str]:
    raw_values = require_list(
        state.get(field),
        f"Step #{step_index} state.{field} must be a list.",
    )
    return {canonical_id(value) for value in raw_values if canonical_id(value)}


def infer_source_for_cover(
    target_id: str,
    state: Dict[str, Any],
    existing_source: Optional[Any],
    *,
    step_index: int,
) -> str:
    retrieved_ids = state_target_ids(state, "retrieved_memory_target_ids", step_index=step_index)
    dialogue_ids = state_target_ids(state, "dialogue_target_ids", step_index=step_index)
    if target_id in retrieved_ids:
        return "episodic_memory"
    if target_id in dialogue_ids:
        return "dialogue"
    if isinstance(existing_source, str) and existing_source.strip():
        return existing_source.strip()
    return "dialogue"


def scaffold_slots_after_step(step: Dict[str, Any], *, step_index: int) -> List[Dict[str, Any]]:
    state = step_state(step, step_index=step_index)
    plan = step_plan(step, step_index=step_index)
    slots = current_target_slots_from_state(state, step_index=step_index)
    slot_by_id = {slot["target_id"]: dict(slot) for slot in slots}
    ordered_ids = [slot["target_id"] for slot in slots]

    for target_id in plan_target_ids(plan, "new_slot_ids", step_index=step_index):
        if target_id not in slot_by_id:
            ordered_ids.append(target_id)
            slot_by_id[target_id] = {
                "target_id": target_id,
                "state": "uncovered",
                "source": None,
            }

    for target_id in plan_target_ids(plan, "cover_slot_ids", step_index=step_index):
        if target_id not in slot_by_id:
            ordered_ids.append(target_id)
            slot_by_id[target_id] = {
                "target_id": target_id,
                "state": "covered",
                "source": infer_source_for_cover(
                    target_id,
                    state,
                    None,
                    step_index=step_index,
                ),
            }
            continue
        slot_by_id[target_id]["state"] = "covered"
        slot_by_id[target_id]["source"] = infer_source_for_cover(
            target_id,
            state,
            slot_by_id[target_id].get("source"),
            step_index=step_index,
        )

    return [slot_by_id[target_id] for target_id in ordered_ids]


def rendering_for_target(renderings: Dict[str, Dict[str, str]], target_id: str) -> Dict[str, str]:
    rendering = renderings.get(target_id)
    if rendering is None:
        raise ValueError(f"Missing valid_target_rendering for target_id={target_id}.")
    return rendering


def answer_seed_for_target(answer_seeds: Dict[str, str], target_id: str) -> str:
    answer_seed = answer_seeds.get(target_id)
    if not isinstance(answer_seed, str) or not answer_seed.strip():
        raise ValueError(f"Missing answer_seed for target_id={target_id}.")
    return answer_seed.strip()


def public_source(raw_source: Any, *, state: str, target_id: str) -> str:
    if state != "covered":
        return "none"
    if raw_source in {"episodic_memory", "memory"}:
        return "memory"
    if raw_source == "dialogue":
        return "dialogue"
    raise ValueError(f"Covered slot {target_id} has invalid source={raw_source!r}.")


def public_active_slots(
    internal_slots: Sequence[Dict[str, Any]],
    *,
    renderings: Dict[str, Dict[str, str]],
    answer_seeds: Dict[str, str],
    slot_id_by_target: Dict[str, str],
    memory_checked_target_ids: Set[str],
    ask_checked_target_ids: Set[str],
) -> List[Dict[str, Any]]:
    public_slots: List[Dict[str, Any]] = []
    for internal_slot in internal_slots:
        target_id = canonical_id(internal_slot.get("target_id"))
        rendering = rendering_for_target(renderings, target_id)
        state = internal_slot.get("state")
        if state not in {"covered", "uncovered"}:
            raise ValueError(f"Slot {target_id} has invalid state={state!r}.")
        source = internal_slot.get("source") if state == "covered" else None
        if source is not None and not isinstance(source, str):
            raise ValueError(f"Slot {target_id} has invalid source.")
        normalized_source = public_source(source, state=state, target_id=target_id)
        public_slots.append(
            {
                "slot_id": slot_ids_for_targets(
                    [target_id],
                    slot_id_by_target=slot_id_by_target,
                    step_index=0,
                )[0],
                "slot_name": rendering["slot"],
                "purpose": rendering["purpose"],
                "state": state,
                "value": rendering["canonical_value"] if state == "covered" else None,
                "memory_check": "checked" if target_id in memory_checked_target_ids else "unchecked",
                "ask_check": "asked" if target_id in ask_checked_target_ids else "unasked",
                "source": normalized_source,
            }
        )
    return public_slots


def covered_slots_for_prompt(
    target_ids: Sequence[str],
    *,
    step: Dict[str, Any],
    step_index: int,
    renderings: Dict[str, Dict[str, str]],
    answer_seeds: Dict[str, str],
    slot_id_by_target: Dict[str, str],
) -> List[Dict[str, Any]]:
    state = step_state(step, step_index=step_index)
    slots: List[Dict[str, Any]] = []
    for target_id in target_ids:
        rendering = rendering_for_target(renderings, target_id)
        source = public_source(
            infer_source_for_cover(
                target_id,
                state,
                None,
                step_index=step_index,
            ),
            state="covered",
            target_id=target_id,
        )
        slots.append(
            {
                "slot_id": slot_ids_for_targets(
                    [target_id],
                    slot_id_by_target=slot_id_by_target,
                    step_index=step_index,
                )[0],
                "slot_name": rendering["slot"],
                "value": rendering["canonical_value"],
                "source": source,
            }
        )
    return slots


def slot_purpose_list(
    target_ids: Sequence[str],
    *,
    renderings: Dict[str, Dict[str, str]],
    slot_id_by_target: Dict[str, str],
) -> List[Dict[str, str]]:
    slots: List[Dict[str, str]] = []
    for target_id in target_ids:
        rendering = rendering_for_target(renderings, target_id)
        slots.append(
            {
                "slot_id": slot_ids_for_targets(
                    [target_id],
                    slot_id_by_target=slot_id_by_target,
                    step_index=0,
                )[0],
                "slot_name": rendering["slot"],
                "purpose": rendering["purpose"],
            }
        )
    return slots


def render_reasoning_prompt(
    template_text: str,
    *,
    task: str,
    active_slots: List[Dict[str, Any]],
    covered_slots: List[Dict[str, Any]],
    newly_activated_slots: List[Dict[str, str]],
    action_target_slots: List[Dict[str, str]],
    action_type: str,
) -> str:
    template = Template(template_text)
    return template.render(
        task=task,
        task_query=task,
        current_active_slot_json_list=json.dumps(active_slots, ensure_ascii=False, indent=2),
        covered_slot_json_list=json.dumps(covered_slots, ensure_ascii=False, indent=2),
        newly_activated_slot_json_list=json.dumps(
            newly_activated_slots,
            ensure_ascii=False,
            indent=2,
        ),
        action_target_slot_json_list=json.dumps(
            action_target_slots,
            ensure_ascii=False,
            indent=2,
        ),
        action_type=action_type,
    )


def render_stop_prompt(
    template_text: str,
    *,
    task: str,
    active_slots: List[Dict[str, Any]],
    covered_slots: List[Dict[str, Any]],
) -> str:
    template = Template(template_text)
    return template.render(
        task=task,
        task_query=task,
        current_active_slot_json_list=json.dumps(active_slots, ensure_ascii=False, indent=2),
        covered_slot_json_list=json.dumps(covered_slots, ensure_ascii=False, indent=2),
    )


def retrieve_action(
    target_ids: Sequence[str],
    *,
    renderings: Dict[str, Dict[str, str]],
) -> str:
    if not target_ids:
        raise ValueError("RETRIEVE step must have at least one execute.target_id.")
    phrases: List[str] = []
    for target_id in target_ids:
        rendering = rendering_for_target(renderings, target_id)
        phrases.append(f"{rendering['slot']}: {rendering['retrieval_phrase']}")
    return "; ".join(phrases)


def ask_action(
    target_ids: Sequence[str],
    *,
    renderings: Dict[str, Dict[str, str]],
) -> str:
    if len(target_ids) != 1:
        raise ValueError(f"ASK step must have exactly one execute.target_id, got {target_ids}.")
    rendering = rendering_for_target(renderings, target_ids[0])
    return rendering["ask_question"]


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


def parse_stop_output(raw_output: str) -> Dict[str, str]:
    parsed = try_parse_json_object(raw_output)
    if parsed is None:
        raise ValueError("STOP model output is not a valid JSON object.")
    expected = {"reasoning", "refined_query"}
    actual = set(parsed)
    if actual != expected:
        raise ValueError(
            f"STOP output fields mismatch; missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}."
        )
    result: Dict[str, str] = {}
    for field in sorted(expected):
        value = parsed.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"STOP output field {field!r} must be a non-empty string.")
        result[field] = value.strip()
    return result


def parse_reasoning_output(raw_output: str) -> str:
    reasoning = raw_output.strip()
    if not reasoning:
        raise ValueError("Reasoning output is empty.")
    reasoning = re.sub(r"^```(?:text)?\s*", "", reasoning, flags=re.IGNORECASE)
    reasoning = re.sub(r"\s*```$", "", reasoning)
    reasoning = reasoning.strip()
    if not reasoning:
        raise ValueError("Reasoning output is empty after cleanup.")
    return reasoning


def validate_step_output(step_output: Dict[str, Any], *, execute_type: str) -> None:
    plan = require_dict(step_output.get("plan"), "Step output is missing plan.")
    reasoning = plan.get("reasoning")
    if not isinstance(reasoning, str) or not reasoning.strip():
        raise ValueError("Step output plan.reasoning must be non-empty.")
    active_slots = require_list(plan.get("active_slots"), "Step output plan.active_slots must be a list.")
    for slot_index, slot_value in enumerate(active_slots, start=1):
        slot = require_dict(slot_value, f"Step output active slot #{slot_index} must be an object.")
        expected_fields = [
            "slot_id",
            "slot_name",
            "purpose",
            "state",
            "value",
            "memory_check",
            "ask_check",
            "source",
        ]
        actual_fields = list(slot)
        if actual_fields != expected_fields:
            raise ValueError(
                f"Step output active slot #{slot_index} fields mismatch; "
                f"expected={expected_fields}, actual={actual_fields}."
            )
        if not isinstance(slot.get("slot_id"), str) or not re.fullmatch(r"s_\d{2,}", slot["slot_id"]):
            raise ValueError(f"Step output active slot #{slot_index} has invalid slot_id.")
        if not isinstance(slot.get("slot_name"), str) or not slot["slot_name"].strip():
            raise ValueError(f"Step output active slot #{slot_index} has empty slot_name.")
        if not isinstance(slot.get("purpose"), str) or not slot["purpose"].strip():
            raise ValueError(f"Step output active slot #{slot_index} has empty purpose.")
        if slot.get("state") not in {"covered", "uncovered"}:
            raise ValueError(f"Step output active slot #{slot_index} has invalid state.")
        if slot.get("memory_check") not in {"checked", "unchecked"}:
            raise ValueError(f"Step output active slot #{slot_index} has invalid memory_check.")
        if slot.get("ask_check") not in {"asked", "unasked"}:
            raise ValueError(f"Step output active slot #{slot_index} has invalid ask_check.")
        if slot.get("state") == "covered":
            if slot.get("source") not in {"memory", "dialogue"}:
                raise ValueError(f"Covered active slot #{slot_index} must have source memory/dialogue.")
            if not isinstance(slot.get("value"), str) or not slot["value"].strip():
                raise ValueError(f"Covered active slot #{slot_index} must have non-empty value.")
        else:
            if slot.get("source") != "none":
                raise ValueError(f"Uncovered active slot #{slot_index} must have source='none'.")
            if slot.get("value") is not None:
                raise ValueError(f"Uncovered active slot #{slot_index} must have value=null.")

    execute = require_dict(step_output.get("execute"), "Step output is missing execute.")
    expected_execute_fields = ["type", "target_slot_ids", "action"]
    actual_execute_fields = list(execute)
    if actual_execute_fields != expected_execute_fields:
        raise ValueError(
            f"Step execute fields mismatch; expected={expected_execute_fields}, actual={actual_execute_fields}."
        )
    if execute.get("type") != execute_type:
        raise ValueError(f"Step execute.type mismatch: {execute.get('type')!r} != {execute_type!r}.")
    target_slot_ids = require_list(
        execute.get("target_slot_ids"),
        "Step execute.target_slot_ids must be a list.",
    )
    for target_slot_id in target_slot_ids:
        if not isinstance(target_slot_id, str) or not re.fullmatch(r"s_\d{2,}", target_slot_id):
            raise ValueError(f"Step execute.target_slot_ids contains invalid id {target_slot_id!r}.")
    action = execute.get("action")
    if not isinstance(action, str) or not action.strip():
        raise ValueError("Step execute.action must be non-empty.")
    if execute_type == "ASK" and "?" not in action:
        raise ValueError("ASK action must be a question.")


def validate_saved_row(row: Dict[str, Any]) -> None:
    for field in ("instance_id", "path_id", "scenario_id", "rollout"):
        if field not in row:
            raise ValueError(f"Saved row is missing {field!r}.")
    if not isinstance(row["rollout"], list) or not row["rollout"]:
        raise ValueError("Saved row rollout must be a non-empty list.")
    for step_index, step in enumerate(row["rollout"], start=1):
        step_obj = require_dict(step, f"Saved row rollout step #{step_index} must be an object.")
        execute = require_dict(step_obj.get("execute"), f"Saved row step #{step_index} is missing execute.")
        execute_type = execute.get("type")
        if execute_type not in {"RETRIEVE", "ASK", "STOP"}:
            raise ValueError(f"Saved row step #{step_index} has invalid execute.type.")
        validate_step_output(step_obj, execute_type=execute_type)


def output_sort_key(row: Dict[str, Any]) -> Tuple[int, int]:
    key = row_key(row)
    if key is None:
        return (10**12, 10**12)
    return key


def output_row(
    *,
    instance_id: Any,
    path_id: int,
    scenario_id: int,
    rollout: List[Dict[str, Any]],
) -> Dict[str, Any]:
    row = {
        "instance_id": instance_id,
        "path_id": path_id,
        "scenario_id": scenario_id,
        "rollout": rollout,
    }
    validate_saved_row(row)
    return row


def write_final_output_row(
    *,
    output_path: Path,
    row: Dict[str, Any],
    overwrite: bool,
) -> bool:
    key = row_key(row)
    if key is None:
        raise ValueError("Generated output row is missing path_id/scenario_id key.")
    with locked_output_path(output_path):
        existing_rows = read_existing_rows(output_path, skip_invalid=overwrite)
        existing_keys = {row_key(existing_row) for existing_row in existing_rows}
        if key in existing_keys and not overwrite:
            return False
        retained_rows = [existing_row for existing_row in existing_rows if row_key(existing_row) != key]
        merged_rows = sorted(retained_rows + [row], key=output_sort_key)
        write_jsonl_atomic(output_path, merged_rows)
    return True


def result_row(
    *,
    instance_id: Any,
    path_id: Optional[int],
    scenario_id: Optional[int],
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
        "path_id": path_id,
        "scenario_id": scenario_id,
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


def partial_path_for_record(output_dir: Path, record: Dict[str, Any]) -> Path:
    instance_label = canonical_id(record.get("instance_label", record["instance_id"]))
    return (
        output_dir
        / "_partial"
        / instance_label
        / f"p{record['path_id']}_s{record['scenario_id']}.json"
    )


def failed_output_path(output_dir: Path, record: Dict[str, Any]) -> Path:
    instance_label = canonical_id(record.get("instance_label", record["instance_id"]))
    return output_dir / "_failed_outputs" / f"{instance_label}.jsonl"


def write_failed_output(
    *,
    output_dir: Path,
    record: Dict[str, Any],
    step_index: int,
    attempt: int,
    error: str,
    raw_output: Optional[str],
    prompt: Optional[str],
) -> None:
    append_jsonl(
        failed_output_path(output_dir, record),
        [
            {
                "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "run_id": RUN_ID,
                "slurm_job_id": SLURM_JOB_ID,
                "instance_id": record["instance_id"],
                "path_id": record["path_id"],
                "scenario_id": record["scenario_id"],
                "step_index": step_index,
                "attempt": attempt,
                "backend": "qwen",
                "model": record["model"],
                "error": error,
                "prompt": prompt,
                "raw_output": raw_output,
            }
        ],
    )


def write_partial_checkpoint(
    *,
    output_dir: Path,
    record: Dict[str, Any],
    rollout_so_far: List[Dict[str, Any]],
    next_step_index: int,
    memory_checked_target_ids: Set[str],
) -> None:
    path = partial_path_for_record(output_dir, record)
    write_json_atomic(
        path,
        {
            "instance_id": record["instance_id"],
            "path_id": record["path_id"],
            "scenario_id": record["scenario_id"],
            "rollout": rollout_so_far,
            "next_step_index": next_step_index,
            "memory_checked_target_ids": sorted(memory_checked_target_ids),
        },
    )


def normalize_saved_step_schema(
    step_output: Dict[str, Any],
    *,
    record: Dict[str, Any],
    step_zero_index: int,
    memory_checked_target_ids: Set[str],
) -> Tuple[Dict[str, Any], Set[str]]:
    step_index = step_zero_index + 1
    plan = require_dict(step_output.get("plan"), f"Saved step #{step_index} is missing plan.")
    reasoning = plan.get("reasoning")
    if not isinstance(reasoning, str) or not reasoning.strip():
        raise ValueError(f"Saved step #{step_index} is missing plan.reasoning.")
    execute = require_dict(step_output.get("execute"), f"Saved step #{step_index} is missing execute.")
    action = execute.get("action")
    if not isinstance(action, str) or not action.strip():
        raise ValueError(f"Saved step #{step_index} is missing execute.action.")

    trajectory_step = require_dict(
        record["trajectory"][step_zero_index],
        f"Trajectory step #{step_index} must be an object.",
    )
    execute_type = execute_type_for_step(trajectory_step, step_index=step_index)
    execute_target_ids = execute_target_ids_for_step(trajectory_step, step_index=step_index)
    state = step_state(trajectory_step, step_index=step_index)
    ask_checked_target_ids = state_target_ids(state, "dialogue_target_ids", step_index=step_index)

    active_slots = public_active_slots(
        scaffold_slots_after_step(trajectory_step, step_index=step_index),
        renderings=record["renderings"],
        answer_seeds=record["answer_seeds"],
        slot_id_by_target=record["slot_id_by_target"],
        memory_checked_target_ids=memory_checked_target_ids,
        ask_checked_target_ids=ask_checked_target_ids,
    )
    normalized_step = {
        "plan": {
            "reasoning": reasoning.strip(),
            "active_slots": active_slots,
        },
        "execute": {
            "type": execute_type,
            "target_slot_ids": slot_ids_for_targets(
                execute_target_ids,
                slot_id_by_target=record["slot_id_by_target"],
                step_index=step_index,
            ),
            "action": action.strip(),
        },
    }
    validate_step_output(normalized_step, execute_type=execute_type)

    checked_after_step = set(memory_checked_target_ids)
    if execute_type == "RETRIEVE":
        checked_after_step.update(execute_target_ids)
    return normalized_step, checked_after_step


def normalize_saved_rollout_schema(
    rollout: Sequence[Dict[str, Any]],
    *,
    record: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Set[str]]:
    if len(rollout) > len(record["trajectory"]):
        raise ValueError(
            f"Partial rollout length {len(rollout)} exceeds trajectory length {len(record['trajectory'])}."
        )
    normalized_rollout: List[Dict[str, Any]] = []
    memory_checked_target_ids: Set[str] = set()
    for step_zero_index, raw_step in enumerate(rollout):
        normalized_step, memory_checked_target_ids = normalize_saved_step_schema(
            require_dict(raw_step, f"Partial step #{step_zero_index + 1} must be an object."),
            record=record,
            step_zero_index=step_zero_index,
            memory_checked_target_ids=memory_checked_target_ids,
        )
        normalized_rollout.append(normalized_step)
    return normalized_rollout, memory_checked_target_ids


def load_partial_checkpoint(
    *,
    output_dir: Path,
    record: Dict[str, Any],
    overwrite: bool,
) -> Tuple[List[Dict[str, Any]], int, Set[str]]:
    if overwrite:
        return [], 1, set()
    path = partial_path_for_record(output_dir, record)
    if not path.exists():
        return [], 1, set()
    obj = common.read_json(path)
    rollout = require_list(obj.get("rollout"), f"Partial checkpoint {path} is missing rollout.")
    next_step_index = obj.get("next_step_index")
    if not isinstance(next_step_index, int) or next_step_index < 1:
        raise ValueError(f"Partial checkpoint {path} has invalid next_step_index.")
    raw_checked = require_list(
        obj.get("memory_checked_target_ids"),
        f"Partial checkpoint {path} is missing memory_checked_target_ids.",
    )
    checkpoint_memory_checked_target_ids = {canonical_id(value) for value in raw_checked if canonical_id(value)}
    raw_rollout = [
        require_dict(step, f"Partial checkpoint {path} has invalid rollout step.")
        for step in rollout
    ]
    normalized_rollout, memory_checked_target_ids = normalize_saved_rollout_schema(
        raw_rollout,
        record=record,
    )
    if checkpoint_memory_checked_target_ids != memory_checked_target_ids:
        print(
            f"Normalized partial checkpoint memory history for {path}: "
            f"{sorted(checkpoint_memory_checked_target_ids)} -> {sorted(memory_checked_target_ids)}"
        )
    if normalized_rollout != raw_rollout:
        print(f"Normalized partial checkpoint active slot schema: {path}")
    return normalized_rollout, next_step_index, memory_checked_target_ids


def remove_partial_checkpoint(output_dir: Path, record: Dict[str, Any]) -> None:
    path = partial_path_for_record(output_dir, record)
    if path.exists():
        path.unlink()


def build_backend(args: argparse.Namespace) -> QwenBackend:
    return QwenBackend(
        model_name_or_path=args.model_path,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        cache_dir=args.model_cache_dir,
        device_map=args.device_map,
    )


def target_ids_used_by_trajectory(trajectory: Sequence[Dict[str, Any]]) -> Set[str]:
    used: Set[str] = set()
    for step_index, raw_step in enumerate(trajectory, start=1):
        step = require_dict(raw_step, f"Trajectory step #{step_index} must be an object.")
        state = step_state(step, step_index=step_index)
        plan = step_plan(step, step_index=step_index)
        used.update(slot["target_id"] for slot in current_target_slots_from_state(state, step_index=step_index))
        used.update(plan_target_ids(plan, "new_slot_ids", step_index=step_index))
        used.update(plan_target_ids(plan, "cover_slot_ids", step_index=step_index))
        used.update(execute_target_ids_for_step(step, step_index=step_index))
    return used


def prepare_records(
    *,
    args: argparse.Namespace,
    trajectory_paths: List[Path],
    rendering_by_instance: Dict[str, Dict[str, Any]],
    output_dir: Path,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, int]]:
    records: List[Dict[str, Any]] = []
    results: List[Dict[str, Any]] = []
    stats = {
        "selected_instances": len(trajectory_paths),
        "selected_paths": 0,
        "selected_scenarios": 0,
        "pending_scenarios": 0,
        "skipped_existing_scenarios": 0,
        "invalid_scenarios": 0,
    }
    path_id_filter = set(args.path_id)
    scenario_id_filter = set(args.scenario_id)

    for trajectory_path in trajectory_paths:
        instance_label = canonical_id(trajectory_path.stem)
        rendering_obj = rendering_by_instance[instance_label]
        output_path = output_dir / f"{instance_label}.jsonl"
        existing_rows = read_existing_rows(output_path, skip_invalid=args.overwrite)
        existing_keys = {key for row in existing_rows for key in [row_key(row)] if key is not None}

        try:
            payload = common.read_json(trajectory_path)
            instance_id = payload.get("instance_id", trajectory_path.stem)
            paths = require_list(payload.get("paths"), f"{trajectory_path} is missing paths list.")
            answer_seeds = load_target_answer_seeds(Path(args.target_dir) / trajectory_path.name)
        except Exception as exc:
            results.append(
                result_row(
                    instance_id=trajectory_path.stem,
                    path_id=None,
                    scenario_id=None,
                    valid=False,
                    skipped=False,
                    output_path=output_path,
                    model=args.model_path,
                    attempt_count=0,
                    mode="input_validation",
                    error=str(exc),
                )
            )
            continue

        renderings = rendering_obj["valid_target_renderings"]
        for raw_path in paths:
            try:
                path_obj = require_dict(raw_path, "Path record must be an object.")
                path_id = int(path_obj["path_id"])
                if path_id_filter and path_id not in path_id_filter:
                    continue
                path_target_ids = target_id_list(
                    path_obj.get("path"),
                    label=f"instance_id={instance_id}, path_id={path_id} path",
                )
                slot_id_by_target = slot_id_map_for_path(path_target_ids)
                stats["selected_paths"] += 1
                scenarios = require_list(
                    path_obj.get("scenarios"),
                    f"instance_id={instance_id}, path_id={path_id} is missing scenarios.",
                )
            except Exception as exc:
                results.append(
                    result_row(
                        instance_id=instance_id,
                        path_id=None,
                        scenario_id=None,
                        valid=False,
                        skipped=False,
                        output_path=output_path,
                        model=args.model_path,
                        attempt_count=0,
                        mode="path_validation",
                        error=str(exc),
                    )
                )
                continue

            for raw_scenario in scenarios:
                try:
                    scenario = require_dict(raw_scenario, "Scenario record must be an object.")
                    scenario_id = int(scenario["scenario_id"])
                    if scenario_id_filter and scenario_id not in scenario_id_filter:
                        continue
                    stats["selected_scenarios"] += 1
                    key = (path_id, scenario_id)
                    if key in existing_keys and not args.overwrite:
                        stats["skipped_existing_scenarios"] += 1
                        results.append(
                            result_row(
                                instance_id=instance_id,
                                path_id=path_id,
                                scenario_id=scenario_id,
                                valid=True,
                                skipped=True,
                                output_path=output_path,
                                model=args.model_path,
                                attempt_count=0,
                                mode="existing",
                                error=None,
                            )
                        )
                        continue
                    trajectory = require_list(
                        scenario.get("trajectory"),
                        f"path_id={path_id}, scenario_id={scenario_id} is missing trajectory.",
                    )
                    if not trajectory:
                        raise ValueError(f"path_id={path_id}, scenario_id={scenario_id} trajectory is empty.")
                    missing_targets = sorted(target_ids_used_by_trajectory(trajectory) - set(renderings))
                    if missing_targets:
                        raise ValueError(
                            f"Missing valid_target_renderings for target ids: {missing_targets}."
                        )
                    missing_answer_seeds = sorted(target_ids_used_by_trajectory(trajectory) - set(answer_seeds))
                    if missing_answer_seeds:
                        raise ValueError(
                            f"Missing answer_seed values for target ids: {missing_answer_seeds}."
                        )
                    missing_slot_ids = sorted(target_ids_used_by_trajectory(trajectory) - set(slot_id_by_target))
                    if missing_slot_ids:
                        raise ValueError(
                            f"Missing path-local slot ids for target ids: {missing_slot_ids}."
                        )
                    for step_index, raw_step in enumerate(trajectory, start=1):
                        step = require_dict(raw_step, f"Trajectory step #{step_index} must be an object.")
                        step_plan(step, step_index=step_index)
                        step_execute(step, step_index=step_index)
                        scaffold_slots_after_step(step, step_index=step_index)
                    records.append(
                        {
                            "instance_id": instance_id,
                            "instance_label": instance_label,
                            "path_id": path_id,
                            "scenario_id": scenario_id,
                            "task": rendering_obj["task"],
                            "renderings": renderings,
                            "answer_seeds": answer_seeds,
                            "slot_id_by_target": slot_id_by_target,
                            "trajectory": trajectory,
                            "output_path": output_path,
                            "model": args.model_path,
                        }
                    )
                    stats["pending_scenarios"] += 1
                    if args.max_records >= 0 and len(records) >= args.max_records:
                        return records, results, stats
                except Exception as exc:
                    stats["invalid_scenarios"] += 1
                    results.append(
                        result_row(
                            instance_id=instance_id,
                            path_id=path_id,
                            scenario_id=raw_scenario.get("scenario_id") if isinstance(raw_scenario, dict) else None,
                            valid=False,
                            skipped=False,
                            output_path=output_path,
                            model=args.model_path,
                            attempt_count=0,
                            mode="scenario_validation",
                            error=str(exc),
                        )
                    )
    return records, results, stats


def generate_step_with_retries(
    *,
    record: Dict[str, Any],
    step_zero_index: int,
    memory_checked_target_ids: Set[str],
    backend: QwenBackend,
    reasoning_template: str,
    stop_template: str,
    output_dir: Path,
    args: argparse.Namespace,
) -> Tuple[Dict[str, Any], int, Set[str]]:
    trajectory = record["trajectory"]
    step = require_dict(
        trajectory[step_zero_index],
        f"Trajectory step #{step_zero_index + 1} must be an object.",
    )
    step_index = step_zero_index + 1
    plan = step_plan(step, step_index=step_index)
    execute_type = execute_type_for_step(step, step_index=step_index)
    execute_target_ids = execute_target_ids_for_step(step, step_index=step_index)
    cover_target_ids = plan_target_ids(plan, "cover_slot_ids", step_index=step_index)
    new_target_ids = plan_target_ids(plan, "new_slot_ids", step_index=step_index)

    checked_after_step = set(memory_checked_target_ids)
    state = step_state(step, step_index=step_index)
    ask_checked_target_ids = state_target_ids(state, "dialogue_target_ids", step_index=step_index)

    internal_slots = scaffold_slots_after_step(step, step_index=step_index)
    active_slots = public_active_slots(
        internal_slots,
        renderings=record["renderings"],
        answer_seeds=record["answer_seeds"],
        slot_id_by_target=record["slot_id_by_target"],
        memory_checked_target_ids=memory_checked_target_ids,
        ask_checked_target_ids=ask_checked_target_ids,
    )
    covered_slots = covered_slots_for_prompt(
        cover_target_ids,
        step=step,
        step_index=step_index,
        renderings=record["renderings"],
        answer_seeds=record["answer_seeds"],
        slot_id_by_target=record["slot_id_by_target"],
    )

    if execute_type == "STOP":
        prompt = render_stop_prompt(
            stop_template,
            task=record["task"],
            active_slots=active_slots,
            covered_slots=covered_slots,
        )
    else:
        prompt = render_reasoning_prompt(
            reasoning_template,
            task=record["task"],
            active_slots=active_slots,
            covered_slots=covered_slots,
            newly_activated_slots=slot_purpose_list(
                new_target_ids,
                renderings=record["renderings"],
                slot_id_by_target=record["slot_id_by_target"],
            ),
            action_target_slots=slot_purpose_list(
                execute_target_ids,
                renderings=record["renderings"],
                slot_id_by_target=record["slot_id_by_target"],
            ),
            action_type=execute_type,
        )

    max_retries = max(0, args.max_retries)
    max_attempts = max_retries + 1
    last_error: Optional[str] = None
    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()

    for attempt in range(1, max_attempts + 1):
        attempt_label = "initial" if attempt == 1 else f"retry {attempt - 1}/{max_retries}"
        raw_output: Optional[str] = None
        try:
            raw_output = backend.generate(SYSTEM_PROMPT, prompt)
            if execute_type == "STOP":
                parsed_stop = parse_stop_output(raw_output)
                reasoning = parsed_stop["reasoning"]
                action = parsed_stop["refined_query"]
            else:
                reasoning = parse_reasoning_output(raw_output)
                if execute_type == "RETRIEVE":
                    action = retrieve_action(execute_target_ids, renderings=record["renderings"])
                elif execute_type == "ASK":
                    action = ask_action(execute_target_ids, renderings=record["renderings"])
                else:
                    raise ValueError(f"Unsupported execute type: {execute_type}")

            step_output = {
                "plan": {
                    "reasoning": reasoning,
                    "active_slots": active_slots,
                },
                "execute": {
                    "type": execute_type,
                    "target_slot_ids": slot_ids_for_targets(
                        execute_target_ids,
                        slot_id_by_target=record["slot_id_by_target"],
                        step_index=step_index,
                    ),
                    "action": action,
                },
            }
            validate_step_output(step_output, execute_type=execute_type)
            if execute_type == "RETRIEVE":
                checked_after_step.update(execute_target_ids)
            return step_output, attempt, checked_after_step
        except Exception as exc:
            last_error = str(exc)
            write_failed_output(
                output_dir=output_dir,
                record=record,
                step_index=step_index,
                attempt=attempt,
                error=f"{last_error} prompt_hash={prompt_hash}",
                raw_output=raw_output,
                prompt=prompt,
            )
            print(
                f"  step {step_index} attempt {attempt}/{max_attempts} ({attempt_label}) failed: "
                f"{common.clip(last_error, 240)}"
            )

    raise ValueError(last_error or f"Step {step_index} failed after {max_attempts} attempts.")


def build_rollout_for_record(
    *,
    record: Dict[str, Any],
    backend: QwenBackend,
    reasoning_template: str,
    stop_template: str,
    output_dir: Path,
    args: argparse.Namespace,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    total_attempts = 0
    try:
        rollout_so_far, next_step_index, memory_checked_target_ids = load_partial_checkpoint(
            output_dir=output_dir,
            record=record,
            overwrite=args.overwrite,
        )

        for existing_step_index, existing_step in enumerate(rollout_so_far, start=1):
            step = require_dict(existing_step, f"Partial step #{existing_step_index} must be an object.")
            expected_type = execute_type_for_step(
                record["trajectory"][existing_step_index - 1],
                step_index=existing_step_index,
            )
            validate_step_output(step, execute_type=expected_type)

        for step_zero_index in range(next_step_index - 1, len(record["trajectory"])):
            print(
                f"Starting step {step_zero_index + 1}/{len(record['trajectory'])} for "
                f"instance_id={record['instance_id']}, path_id={record['path_id']}, "
                f"scenario_id={record['scenario_id']}."
            )
            step_output, attempt_count, memory_checked_target_ids = generate_step_with_retries(
                record=record,
                step_zero_index=step_zero_index,
                memory_checked_target_ids=memory_checked_target_ids,
                backend=backend,
                reasoning_template=reasoning_template,
                stop_template=stop_template,
                output_dir=output_dir,
                args=args,
            )
            total_attempts += attempt_count
            rollout_so_far.append(step_output)
            write_partial_checkpoint(
                output_dir=output_dir,
                record=record,
                rollout_so_far=rollout_so_far,
                next_step_index=step_zero_index + 2,
                memory_checked_target_ids=memory_checked_target_ids,
            )

        final_row = output_row(
            instance_id=record["instance_id"],
            path_id=record["path_id"],
            scenario_id=record["scenario_id"],
            rollout=rollout_so_far,
        )
        final_written = write_final_output_row(
            output_path=Path(record["output_path"]),
            row=final_row,
            overwrite=args.overwrite,
        )
        remove_partial_checkpoint(output_dir, record)
        return final_row if final_written else None, result_row(
            instance_id=record["instance_id"],
            path_id=record["path_id"],
            scenario_id=record["scenario_id"],
            valid=True,
            skipped=not final_written,
            output_path=Path(record["output_path"]),
            model=args.model_path,
            attempt_count=total_attempts,
            mode="generated",
            error=None,
        )
    except Exception as exc:
        return None, result_row(
            instance_id=record["instance_id"],
            path_id=record["path_id"],
            scenario_id=record["scenario_id"],
            valid=False,
            skipped=False,
            output_path=Path(record["output_path"]),
            model=args.model_path,
            attempt_count=total_attempts,
            mode="generated",
            error=str(exc),
        )


def print_dry_run_summary(
    *,
    records: List[Dict[str, Any]],
    initial_results: List[Dict[str, Any]],
    stats: Dict[str, int],
    missing_rendering_paths: List[Path],
) -> None:
    skipped_existing = sum(1 for row in initial_results if row.get("skipped"))
    invalid_inputs = sum(
        1 for row in initial_results if not row.get("valid") and not row.get("skipped")
    )
    total_steps = sum(len(record["trajectory"]) for record in records)
    step_type_counts: Dict[str, int] = {}
    for record in records:
        for step_index, step in enumerate(record["trajectory"], start=1):
            execute_type = execute_type_for_step(step, step_index=step_index)
            step_type_counts[execute_type] = step_type_counts.get(execute_type, 0) + 1

    print("Dry run summary")
    print(f"  selected_instances_with_renderings: {stats['selected_instances']}")
    print(f"  missing_rendering_instances: {len(missing_rendering_paths)}")
    print(f"  selected_paths: {stats['selected_paths']}")
    print(f"  selected_scenarios: {stats['selected_scenarios']}")
    print(f"  pending_scenarios: {len(records)}")
    print(f"  pending_steps: {total_steps}")
    print(f"  pending_step_types: {step_type_counts}")
    print(f"  skipped_existing_scenarios: {skipped_existing}")
    print(f"  invalid_input_records: {invalid_inputs}")
    for record in records[:10]:
        print(
            "  pending: "
            f"instance_id={record['instance_id']} "
            f"path_id={record['path_id']} "
            f"scenario_id={record['scenario_id']} "
            f"steps={len(record['trajectory'])}"
        )
    if len(records) > 10:
        print(f"  ... {len(records) - 10} more pending scenarios")
    if missing_rendering_paths:
        preview = ", ".join(path.stem for path in missing_rendering_paths[:20])
        suffix = "" if len(missing_rendering_paths) <= 20 else " ..."
        print(f"  missing_rendering_instance_preview: {preview}{suffix}")


def main() -> None:
    args = parse_args()
    dry_run = bool(args.dry_run)
    output_dir = Path(args.output_dir)
    summary_path = output_dir / "_sft_results.jsonl"

    rendering_by_instance = load_renderings(Path(args.rendering_file))
    trajectory_paths, missing_rendering_paths = selected_trajectory_paths(
        args=args,
        rendering_by_instance=rendering_by_instance,
    )
    reasoning_template = common.read_text(args.reasoning_prompt)
    stop_template = common.read_text(args.stop_prompt)

    records, initial_results, stats = prepare_records(
        args=args,
        trajectory_paths=trajectory_paths,
        rendering_by_instance=rendering_by_instance,
        output_dir=output_dir,
    )

    if dry_run:
        print_dry_run_summary(
            records=records,
            initial_results=initial_results,
            stats=stats,
            missing_rendering_paths=missing_rendering_paths,
        )
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    if initial_results:
        write_results_summary(summary_path, initial_results, checkpoint=True)

    if not records:
        print("No pending rollout scenarios to generate.")
        print(f"Done. Summary path: {summary_path}")
        return

    backend = build_backend(args)
    success_count = 0
    failure_count = 0

    for record_index, record in enumerate(records, start=1):
        print(
            f"Starting scenario {record_index}/{len(records)}: "
            f"instance_id={record['instance_id']}, path_id={record['path_id']}, "
            f"scenario_id={record['scenario_id']}, steps={len(record['trajectory'])}."
        )
        final_row, result = build_rollout_for_record(
            record=record,
            backend=backend,
            reasoning_template=reasoning_template,
            stop_template=stop_template,
            output_dir=output_dir,
            args=args,
        )
        write_results_summary(summary_path, [result], checkpoint=True)
        if result.get("valid"):
            success_count += 1
            if final_row is not None:
                print(
                    f"Wrote rollout for instance_id={record['instance_id']}, "
                    f"path_id={record['path_id']}, scenario_id={record['scenario_id']} "
                    f"to {record['output_path']}."
                )
        else:
            failure_count += 1
            print(
                f"Failed rollout for instance_id={record['instance_id']}, "
                f"path_id={record['path_id']}, scenario_id={record['scenario_id']}: "
                f"{common.clip(str(result.get('error')), 240)}"
            )

    print(
        f"Done. Generated valid scenarios={success_count}, failed scenarios={failure_count}. "
        f"Outputs saved under: {output_dir}"
    )
    print(f"Summary rows appended to: {summary_path}")
    print(f"Finished at {time.strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
