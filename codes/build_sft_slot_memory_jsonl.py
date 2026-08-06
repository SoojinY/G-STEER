#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from utils import common
from utils.paths import package_root


PROJECT_ROOT = package_root()
DEFAULT_ROLLOUT_DIR = PROJECT_ROOT / "data/offline_sft_rollouts"
DEFAULT_TRAJECTORY_DIR = PROJECT_ROOT / "data/intent_elicitation_trajectories"
DEFAULT_RENDERING_FILE = (
    PROJECT_ROOT / "data/offline_target_renderings/valid_target_renderings.jsonl"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "balanced/offline_sft_slot_memory"
MEMORY_JSONL_NAME = "slot_memory_by_target.jsonl"
BY_USER_DIR_NAME = "by_user"
MANIFEST_NAME = "slot_memory_manifest.json"
RENDERING_FIELDS = {"slot", "purpose", "canonical_value"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build target-level slot memory JSONL and per-user shards from SFT rollouts."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--rollout-dir", type=Path, default=DEFAULT_ROLLOUT_DIR)
    parser.add_argument("--trajectory-dir", type=Path, default=DEFAULT_TRAJECTORY_DIR)
    parser.add_argument("--rendering-file", type=Path, default=DEFAULT_RENDERING_FILE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def maybe_int(value: Any) -> Any:
    text = str(value)
    if text.isdigit():
        return int(text)
    return value


def rollout_paths(rollout_dir: Path) -> List[Path]:
    return sorted(
        [
            path
            for path in rollout_dir.glob("*.jsonl")
            if path.is_file()
            and not path.name.startswith("_")
            and not path.name.endswith(".lock")
        ],
        key=common.input_sort_key,
    )


def load_trajectories(trajectory_dir: Path) -> Dict[str, Dict[int, List[str]]]:
    paths_by_instance: Dict[str, Dict[int, List[str]]] = {}
    for path in sorted(trajectory_dir.glob("*.json"), key=common.input_sort_key):
        obj = common.read_json(path)
        instance_id = common.canonical_id(obj.get("instance_id", path.stem))
        if not instance_id:
            raise ValueError(f"Trajectory file is missing instance_id: {path}")

        path_rows = obj.get("paths")
        if not isinstance(path_rows, list):
            raise ValueError(f"Trajectory file must contain paths list: {path}")

        by_path_id: Dict[int, List[str]] = {}
        for path_row in path_rows:
            if not isinstance(path_row, dict):
                raise ValueError(f"Invalid trajectory path row in {path}")
            path_id = path_row.get("path_id")
            target_path = path_row.get("path")
            if not isinstance(path_id, int):
                raise ValueError(f"Trajectory path has invalid path_id in {path}: {path_id!r}")
            if not isinstance(target_path, list) or not target_path:
                raise ValueError(f"Trajectory path {instance_id}/{path_id} has no target path.")

            clean_targets = [common.canonical_id(target_id) for target_id in target_path]
            if any(not target_id for target_id in clean_targets):
                raise ValueError(f"Trajectory path {instance_id}/{path_id} has an empty target id.")
            by_path_id[path_id] = clean_targets
        paths_by_instance[instance_id] = by_path_id
    return paths_by_instance


def load_renderings(rendering_file: Path) -> Dict[str, Dict[str, Any]]:
    renderings_by_instance: Dict[str, Dict[str, Any]] = {}
    for _, row in common.read_jsonl(rendering_file):
        instance_id = common.canonical_id(row.get("instance_id"))
        if not instance_id:
            raise ValueError(f"Rendering row is missing instance_id: {rendering_file}")

        user_id = common.canonical_id(row.get("user_id"))
        if not user_id:
            raise ValueError(f"Rendering row for instance_id={instance_id} is missing user_id.")

        raw_renderings = row.get("valid_target_renderings")
        if not isinstance(raw_renderings, dict):
            raise ValueError(f"Rendering row for instance_id={instance_id} has invalid renderings.")

        clean_renderings: Dict[str, Dict[str, str]] = {}
        for raw_target_id, rendering in raw_renderings.items():
            target_id = common.canonical_id(raw_target_id)
            if not target_id:
                raise ValueError(f"Rendering row for instance_id={instance_id} has empty target_id.")
            if not isinstance(rendering, dict):
                raise ValueError(f"Rendering {instance_id}/{target_id} must be an object.")

            missing = sorted(
                field for field in RENDERING_FIELDS if not common.canonical_id(rendering.get(field))
            )
            if missing:
                raise ValueError(f"Rendering {instance_id}/{target_id} is missing fields: {missing}")

            clean_renderings[target_id] = {
                "slot": common.canonical_id(rendering["slot"]),
                "purpose": common.canonical_id(rendering["purpose"]),
                "canonical_value": common.canonical_id(rendering["canonical_value"]),
            }
        renderings_by_instance[instance_id] = {
            "instance_id": row.get("instance_id"),
            "user_id": user_id,
            "renderings": clean_renderings,
        }
    return renderings_by_instance


def text_for_memory(slot_name: str, purpose: str, value: str) -> str:
    return f"Slot: {slot_name}\nPurpose: {purpose}\nValue: {value}"


def observed_context(
    *,
    path_id: Any,
    scenario_id: Any,
    slot_id: str,
    slot: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "path_id": path_id,
        "scenario_id": scenario_id,
        "slot_id": slot_id,
        "source": slot.get("source"),
        "memory_check": slot.get("memory_check"),
        "ask_check": slot.get("ask_check"),
    }


def latest_covered_slots_by_target(
    row: Dict[str, Any],
    slot_to_target: Dict[str, str],
) -> Dict[str, Tuple[str, Dict[str, Any]]]:
    rollout = row.get("rollout")
    if not isinstance(rollout, list):
        raise ValueError("Rollout row is missing rollout list.")

    latest: Dict[str, Tuple[str, Dict[str, Any]]] = {}
    for step in rollout:
        if not isinstance(step, dict):
            continue
        active_slots = step.get("plan", {}).get("active_slots", [])
        if not isinstance(active_slots, list):
            continue
        for slot in active_slots:
            if not isinstance(slot, dict) or slot.get("state") != "covered":
                continue
            value = slot.get("value")
            if not isinstance(value, str) or not value.strip():
                continue

            slot_id = common.canonical_id(slot.get("slot_id"))
            target_id = slot_to_target.get(slot_id)
            if target_id is None:
                raise ValueError(f"Could not map local slot_id={slot_id!r} to target_id.")
            latest[target_id] = (slot_id, slot)
    return latest


def context_sort_key(context: Dict[str, Any]) -> Tuple[Tuple[int, Any], Tuple[int, Any], str]:
    return (
        common.value_sort_key(context.get("path_id")),
        common.value_sort_key(context.get("scenario_id")),
        str(context.get("slot_id", "")),
    )


def record_sort_key(row: Dict[str, Any]) -> Tuple[Tuple[int, Any], Tuple[int, Any], str]:
    metadata = row["metadata"]
    return (
        common.user_sort_key(metadata["user_id"]),
        common.value_sort_key(metadata["instance_id"]),
        row["target_id"],
    )


def build_records(
    *,
    rollout_files: Sequence[Path],
    trajectories: Dict[str, Dict[int, List[str]]],
    renderings: Dict[str, Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    records: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    seen_contexts: Dict[Tuple[str, str, str], set[Tuple[str, str, str, str]]] = {}
    stats = {
        "rollout_files": len(rollout_files),
        "rollout_rows": 0,
        "covered_contexts": 0,
        "memory_records": 0,
    }

    for rollout_file in rollout_files:
        for line_number, row in common.read_jsonl(rollout_file):
            stats["rollout_rows"] += 1
            instance_id = common.canonical_id(row.get("instance_id"))
            path_id = row.get("path_id")
            scenario_id = row.get("scenario_id")
            if not instance_id:
                raise ValueError(f"{rollout_file}:{line_number} is missing instance_id.")
            if not isinstance(path_id, int):
                raise ValueError(f"{rollout_file}:{line_number} has invalid path_id={path_id!r}.")
            if not isinstance(scenario_id, int):
                raise ValueError(f"{rollout_file}:{line_number} has invalid scenario_id={scenario_id!r}.")

            path_targets = trajectories.get(instance_id, {}).get(path_id)
            if not path_targets:
                raise ValueError(
                    f"No trajectory path found for instance_id={instance_id}, path_id={path_id}."
                )
            rendering_row = renderings.get(instance_id)
            if not rendering_row:
                raise ValueError(f"No target rendering found for instance_id={instance_id}.")

            user_id = rendering_row["user_id"]
            slot_to_target = {
                f"s_{index:02d}": target_id
                for index, target_id in enumerate(path_targets, start=1)
            }
            for target_id, (slot_id, slot) in latest_covered_slots_by_target(row, slot_to_target).items():
                rendering = rendering_row["renderings"].get(target_id)
                if not rendering:
                    raise ValueError(f"No rendering for instance_id={instance_id}, target_id={target_id}.")

                expected = (
                    rendering["slot"],
                    rendering["purpose"],
                    rendering["canonical_value"],
                )
                actual = (
                    common.canonical_id(slot.get("slot_name")),
                    common.canonical_id(slot.get("purpose")),
                    common.canonical_id(slot.get("value")),
                )
                if actual != expected:
                    raise ValueError(
                        "Rollout slot text does not match canonical rendering for "
                        f"instance_id={instance_id}, path_id={path_id}, "
                        f"scenario_id={scenario_id}, slot_id={slot_id}, target_id={target_id}: "
                        f"actual={actual!r}, expected={expected!r}"
                    )

                key = (user_id, instance_id, target_id)
                if key not in records:
                    instance_value = rendering_row["instance_id"]
                    records[key] = {
                        "memory_id": f"{user_id}:{instance_id}:{target_id}",
                        "text": text_for_memory(*expected),
                        "target_id": target_id,
                        "slot_name": expected[0],
                        "purpose": expected[1],
                        "value": expected[2],
                        "metadata": {
                            "user_id": user_id,
                            "instance_id": maybe_int(instance_value),
                            "target_id": target_id,
                            "target_scope": "instance_local",
                            "observed_contexts": [],
                        },
                    }
                    seen_contexts[key] = set()

                context = observed_context(
                    path_id=path_id,
                    scenario_id=scenario_id,
                    slot_id=slot_id,
                    slot=slot,
                )
                context_key = (
                    str(path_id),
                    str(scenario_id),
                    slot_id,
                    str(context.get("source")),
                )
                if context_key not in seen_contexts[key]:
                    records[key]["metadata"]["observed_contexts"].append(context)
                    seen_contexts[key].add(context_key)
                    stats["covered_contexts"] += 1

    rows = sorted(records.values(), key=record_sort_key)
    for row in rows:
        row["metadata"]["observed_contexts"] = sorted(
            row["metadata"]["observed_contexts"],
            key=context_sort_key,
        )
    stats["memory_records"] = len(rows)
    return rows, stats


def group_by_user(rows: Sequence[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    by_user: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        by_user.setdefault(row["metadata"]["user_id"], []).append(row)
    return by_user


def write_by_user(rows: Sequence[Dict[str, Any]], by_user_dir: Path) -> None:
    by_user_dir.mkdir(parents=True, exist_ok=True)
    for user_id, user_rows in sorted(
        group_by_user(rows).items(),
        key=lambda item: common.user_sort_key(item[0]),
    ):
        output_path = by_user_dir / f"{common.safe_user_filename(user_id)}.jsonl"
        common.write_jsonl_atomic(output_path, user_rows)


def build_manifest(
    *,
    rows: Sequence[Dict[str, Any]],
    output_file: Path,
    by_user_dir: Path,
    stats: Dict[str, int],
) -> Dict[str, Any]:
    users = []
    for user_id, user_rows in sorted(
        group_by_user(rows).items(),
        key=lambda item: common.user_sort_key(item[0]),
    ):
        users.append(
            {
                "user_id": user_id,
                "memory_count": len(user_rows),
                "observed_context_count": sum(
                    len(row["metadata"]["observed_contexts"]) for row in user_rows
                ),
                "jsonl_path": str(
                    (by_user_dir / f"{common.safe_user_filename(user_id)}.jsonl").resolve()
                ),
                "faiss_namespace": user_id,
            }
        )

    return {
        "output_file": str(output_file.resolve()),
        "by_user_dir": str(by_user_dir.resolve()),
        "total_memory_count": len(rows),
        "total_observed_context_count": sum(
            len(row["metadata"]["observed_contexts"]) for row in rows
        ),
        "faiss_layout": "one_index_or_namespace_per_user",
        "stats": stats,
        "users": users,
    }


def main() -> None:
    args = parse_args()
    rollout_files = rollout_paths(args.rollout_dir)
    if not rollout_files:
        raise ValueError(f"No rollout JSONL files found in {args.rollout_dir}.")

    output_file = args.output_dir / MEMORY_JSONL_NAME
    by_user_dir = args.output_dir / BY_USER_DIR_NAME
    manifest_file = args.output_dir / MANIFEST_NAME
    rows, stats = build_records(
        rollout_files=rollout_files,
        trajectories=load_trajectories(args.trajectory_dir),
        renderings=load_renderings(args.rendering_file),
    )

    common.write_jsonl_atomic(output_file, rows)
    write_by_user(rows, by_user_dir)
    common.write_json_atomic(
        manifest_file,
        build_manifest(
            rows=rows,
            output_file=output_file,
            by_user_dir=by_user_dir,
            stats=stats,
        ),
    )

    print(f"Wrote {len(rows)} target-level memories to {output_file}")
    print(f"Wrote per-user memory shards to {by_user_dir}")
    print(f"Wrote manifest to {manifest_file}")
    print(
        "Processed "
        f"{stats['rollout_files']} rollout files, {stats['rollout_rows']} rollout rows, "
        f"{stats['covered_contexts']} observed contexts."
    )


if __name__ == "__main__":
    main()
