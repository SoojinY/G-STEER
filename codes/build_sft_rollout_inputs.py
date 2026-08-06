#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import copy
import importlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from utils import common
from utils.paths import package_root

PROJECT_ROOT = package_root()
DEFAULT_ROLLOUT_DIR = PROJECT_ROOT / "data/offline_sft_rollouts"
DEFAULT_TRAJECTORY_DIR = PROJECT_ROOT / "data/intent_elicitation_trajectories"
DEFAULT_TARGET_DIR = PROJECT_ROOT / "data/elicitation_targets_valid"
DEFAULT_MEMORY_FILE = (
    PROJECT_ROOT / "data/offline_target_renderings/offline_user_memory_by_instance_gpt54.jsonl"
)
DEFAULT_FAISS_DIR = PROJECT_ROOT / "balanced/offline_sft_slot_memory/faiss_by_user"
DEFAULT_MODEL_CACHE_DIR = PROJECT_ROOT / "models"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "balanced/offline_sft_input"
DEFAULT_SEARCH_K = 15
DEFAULT_TOP_K = 3
NO_VALUE_PROFILE = "NO_VALUE"
NO_USER_MEMORY = "NO USER MEMORY"

canonical_id = common.canonical_id
input_sort_key = common.input_sort_key
read_json = common.read_json
read_jsonl = common.read_jsonl
requested_ids = common.requested_values
safe_user_filename = common.safe_user_filename
value_sort_key = common.value_sort_key
write_json_atomic = common.write_json_atomic
write_jsonl_atomic = common.write_jsonl_atomic


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build SFT rollout rows with precomputed input fields and FAISS memories.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--rollout-dir", type=Path, default=DEFAULT_ROLLOUT_DIR)
    parser.add_argument("--trajectory-dir", type=Path, default=DEFAULT_TRAJECTORY_DIR)
    parser.add_argument("--target-dir", type=Path, default=DEFAULT_TARGET_DIR)
    parser.add_argument("--memory-file", type=Path, default=DEFAULT_MEMORY_FILE)
    parser.add_argument("--faiss-dir", type=Path, default=DEFAULT_FAISS_DIR)
    parser.add_argument("--model-cache-dir", type=Path, default=DEFAULT_MODEL_CACHE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--search-k",
        type=int,
        default=DEFAULT_SEARCH_K,
        help="Number of raw FAISS hits to retrieve before same-instance filtering.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Number of memories to expose per slot after filtering/gold insertion.",
    )
    parser.add_argument("--device", default=None, help="SentenceTransformer device, e.g. cuda:0 or cpu.")
    parser.add_argument("--instance-id", action="append", default=[])
    parser.add_argument("--instance-ids", default="")
    parser.add_argument("--sample-k", type=int, default=-1, help="Only process first K rollout files.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load and validate inputs, but do not write output files or load FAISS/model deps.",
    )
    return parser.parse_args()


def normalized_text(value: Any) -> str:
    return re.sub(r"\s+", " ", canonical_id(value)).casefold()


def maybe_int(value: Any) -> Any:
    text = str(value)
    if text.isdigit():
        return int(text)
    return value


def import_required(module_name: str, install_hint: str) -> Any:
    try:
        return importlib.import_module(module_name)
    except Exception as exc:
        raise RuntimeError(
            f"Missing dependency {module_name!r}. Install it first, for example:\n"
            f"  {install_hint}"
        ) from exc


def rollout_paths(rollout_dir: Path, requested_instances: set[str], sample_k: int) -> List[Path]:
    paths = [
        path
        for path in rollout_dir.glob("*.jsonl")
        if path.is_file()
        and not path.name.startswith("_")
        and not path.name.endswith(".lock")
        and (not requested_instances or path.stem in requested_instances)
    ]
    paths = sorted(paths, key=input_sort_key)
    if sample_k >= 0:
        paths = paths[:sample_k]
    if not paths:
        raise ValueError(f"No rollout JSONL files selected from {rollout_dir}.")
    return paths


def load_targets(target_dir: Path, requested_instances: set[str]) -> Dict[str, Dict[str, Any]]:
    by_instance: Dict[str, Dict[str, Any]] = {}
    for path in sorted(target_dir.glob("*.json"), key=input_sort_key):
        if requested_instances and path.stem not in requested_instances:
            continue
        obj = read_json(path)
        instance_id = canonical_id(obj.get("instance_id", path.stem))
        targets = obj.get("elicitation_targets")
        if not instance_id or not isinstance(targets, list):
            raise ValueError(f"Invalid target file: {path}")
        targets_by_id: Dict[str, Dict[str, Any]] = {}
        target_id_by_slot_name: Dict[str, str] = {}
        for target in targets:
            if not isinstance(target, dict):
                continue
            target_id = canonical_id(target.get("target_id"))
            slot_name = canonical_id(target.get("elicitation_target"))
            if not target_id or not slot_name:
                continue
            targets_by_id[target_id] = target
            target_id_by_slot_name[normalized_text(slot_name)] = target_id
        by_instance[instance_id] = {
            "instance_id": maybe_int(instance_id),
            "task": canonical_id(obj.get("task")),
            "user_id": canonical_id(obj.get("user_id")),
            "targets_by_id": targets_by_id,
            "target_id_by_slot_name": target_id_by_slot_name,
        }
    return by_instance


def load_user_profiles(path: Path) -> Dict[str, str]:
    profiles: Dict[str, str] = {}
    if not path.exists():
        return profiles
    for _, row in read_jsonl(path):
        instance_id = canonical_id(row.get("instance_id"))
        profile = row.get("profile_memory")
        if instance_id and isinstance(profile, str) and profile.strip():
            profiles[instance_id] = profile.strip()
    return profiles


def load_trajectories(trajectory_dir: Path, requested_instances: set[str]) -> Dict[str, Dict[int, Dict[str, Any]]]:
    by_instance: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for path in sorted(trajectory_dir.glob("*.json"), key=input_sort_key):
        if requested_instances and path.stem not in requested_instances:
            continue
        obj = read_json(path)
        instance_id = canonical_id(obj.get("instance_id", path.stem))
        paths = obj.get("paths")
        if not instance_id or not isinstance(paths, list):
            raise ValueError(f"Invalid trajectory file: {path}")
        by_path: Dict[int, Dict[str, Any]] = {}
        for path_row in paths:
            if not isinstance(path_row, dict):
                continue
            path_id = path_row.get("path_id")
            target_path = path_row.get("path")
            scenarios = path_row.get("scenarios")
            if not isinstance(path_id, int) or not isinstance(target_path, list):
                raise ValueError(f"Invalid trajectory path row in {path}")
            clean_path = [canonical_id(target_id) for target_id in target_path]
            scenario_by_id: Dict[int, Dict[str, Any]] = {}
            if isinstance(scenarios, list):
                for scenario in scenarios:
                    if not isinstance(scenario, dict) or not isinstance(scenario.get("scenario_id"), int):
                        continue
                    scenario_by_id[scenario["scenario_id"]] = scenario
            by_path[path_id] = {
                "path": clean_path,
                "scenarios": scenario_by_id,
            }
        by_instance[instance_id] = by_path
    return by_instance


def slot_id_by_target(path_targets: Sequence[str]) -> Dict[str, str]:
    return {target_id: f"s_{index:02d}" for index, target_id in enumerate(path_targets, start=1)}


def target_id_by_slot(path_targets: Sequence[str]) -> Dict[str, str]:
    return {f"s_{index:02d}": target_id for index, target_id in enumerate(path_targets, start=1)}


def slot_by_id(slots: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {
        canonical_id(slot.get("slot_id")): slot
        for slot in slots
        if isinstance(slot, dict) and canonical_id(slot.get("slot_id"))
    }


def mark_action_checked(slots: Sequence[Dict[str, Any]], execute: Dict[str, Any]) -> List[Dict[str, Any]]:
    next_slots = copy.deepcopy(list(slots))
    by_id = slot_by_id(next_slots)
    execute_type = execute.get("type")
    raw_target_slot_ids = execute.get("target_slot_ids")
    target_slot_ids = raw_target_slot_ids if isinstance(raw_target_slot_ids, list) else []
    for raw_slot_id in target_slot_ids:
        slot = by_id.get(canonical_id(raw_slot_id))
        if not slot:
            continue
        if execute_type == "RETRIEVE":
            slot["memory_check"] = "checked"
        elif execute_type == "ASK":
            slot["ask_check"] = "asked"
    return next_slots


def format_recent_dialogue(dialogue_turns: Sequence[Dict[str, str]]) -> str:
    if not dialogue_turns:
        return "NONE"
    lines: List[str] = []
    for turn in dialogue_turns:
        slot_id = turn["slot_id"]
        lines.append(f"{slot_id} question: {turn['question']}")
        lines.append(f"answer: {turn['answer']}")
    return "\n".join(lines)


def query_parts(action: Any) -> List[str]:
    text = canonical_id(action)
    if not text:
        return []
    return [part.strip() for part in text.split(";") if part.strip()]


def compact_memory(row: Dict[str, Any]) -> Dict[str, str]:
    return {
        "slot_name": canonical_id(row.get("slot_name")),
        "purpose": canonical_id(row.get("purpose")),
        "value": canonical_id(row.get("value")),
    }


def render_retrieved_memory(blocks: Sequence[Dict[str, Any]]) -> str:
    if not blocks:
        return "NONE"
    if all(not block["memories"] for block in blocks):
        return NO_USER_MEMORY
    rendered: List[str] = []
    for block in blocks:
        memories = [compact_memory(row) for row in block["memories"]]
        rendered.append(f"{block['slot_id']} | {block['query']}:\n" + json.dumps(memories, ensure_ascii=False, indent=2))
    return "\n".join(rendered)


def validate_slot_target_alignment(
    *,
    instance_id: str,
    path_id: int,
    scenario_id: int,
    slot: Dict[str, Any],
    slot_to_target: Dict[str, str],
    target_info: Dict[str, Any],
) -> None:
    slot_id = canonical_id(slot.get("slot_id"))
    target_id = slot_to_target.get(slot_id)
    if not target_id:
        raise ValueError(
            f"Could not restore target_id for instance={instance_id}, path={path_id}, "
            f"scenario={scenario_id}, slot_id={slot_id!r}"
        )
    slot_name = normalized_text(slot.get("slot_name"))
    expected_target_id = target_info["target_id_by_slot_name"].get(slot_name)
    if expected_target_id and expected_target_id != target_id:
        raise ValueError(
            f"Slot/target mismatch for instance={instance_id}, path={path_id}, "
            f"scenario={scenario_id}, slot_id={slot_id}: path target={target_id}, "
            f"slot-name target={expected_target_id}"
        )
    target = target_info["targets_by_id"].get(target_id)
    if not target:
        raise ValueError(f"Missing target metadata for instance={instance_id}, target_id={target_id}")


class FaissMemorySearcher:
    def __init__(
        self,
        *,
        faiss_dir: Path,
        model_cache_dir: Path,
        device: Optional[str],
        search_k: int,
    ) -> None:
        self.faiss_dir = faiss_dir
        self.search_k = search_k
        self.faiss = import_required("faiss", "pip install faiss-cpu")
        self.numpy = import_required("numpy", "pip install numpy")
        sentence_transformers = import_required(
            "sentence_transformers",
            "pip install sentence-transformers",
        )

        manifest_path = faiss_dir / "faiss_manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Missing FAISS manifest: {manifest_path}. "
                "Run build_sft_slot_memory_faiss.py first."
            )
        self.manifest = read_json(manifest_path)
        self.metric = canonical_id(self.manifest.get("metric")) or "cosine"
        self.model_name = canonical_id(self.manifest.get("model")) or "BAAI/bge-large-en-v1.5"
        model_cache_dir.mkdir(parents=True, exist_ok=True)
        kwargs: Dict[str, Any] = {}
        if device:
            kwargs["device"] = device
        self.model = sentence_transformers.SentenceTransformer(
            self.model_name,
            cache_folder=str(model_cache_dir),
            **kwargs,
        )
        self.index_cache: Dict[str, Any] = {}
        self.meta_cache: Dict[str, List[Dict[str, Any]]] = {}
        self.gold_cache: Dict[str, Dict[Tuple[str, str], Dict[str, Any]]] = {}
        self.raw_search_cache: Dict[Tuple[str, str], List[Tuple[float, Dict[str, Any]]]] = {}

    def load_user(self, user_id: str) -> None:
        if user_id in self.index_cache:
            return
        filename = safe_user_filename(user_id)
        index_path = self.faiss_dir / f"{filename}.faiss"
        meta_path = self.faiss_dir / f"{filename}.meta.jsonl"
        if not index_path.exists() or not meta_path.exists():
            raise FileNotFoundError(
                f"Missing FAISS files for user_id={user_id}: {index_path}, {meta_path}"
            )
        self.index_cache[user_id] = self.faiss.read_index(str(index_path))
        meta_rows = [row for _, row in read_jsonl(meta_path)]
        self.meta_cache[user_id] = meta_rows
        self.gold_cache[user_id] = {
            (
                canonical_id(row.get("metadata", {}).get("instance_id")),
                canonical_id(row.get("target_id")),
            ): row
            for row in meta_rows
        }

    def raw_search(self, user_id: str, query: str) -> List[Tuple[float, Dict[str, Any]]]:
        cache_key = (user_id, query)
        if cache_key in self.raw_search_cache:
            return self.raw_search_cache[cache_key]
        self.load_user(user_id)
        index = self.index_cache[user_id]
        meta_rows = self.meta_cache[user_id]
        vector = self.model.encode([query], convert_to_numpy=True)
        vector = self.numpy.asarray(vector, dtype="float32")
        if self.metric == "cosine":
            self.faiss.normalize_L2(vector)
        scores, indices = index.search(vector, min(self.search_k, index.ntotal))
        results: List[Tuple[float, Dict[str, Any]]] = []
        for score, index_id in zip(scores[0], indices[0]):
            if index_id < 0:
                continue
            results.append((float(score), meta_rows[int(index_id)]))
        self.raw_search_cache[cache_key] = results
        return results

    def gold_memory(self, user_id: str, instance_id: str, target_id: str) -> Dict[str, Any]:
        self.load_user(user_id)
        row = self.gold_cache[user_id].get((canonical_id(instance_id), canonical_id(target_id)))
        if row is None:
            raise ValueError(
                f"Missing gold memory for user_id={user_id}, instance_id={instance_id}, "
                f"target_id={target_id}"
            )
        return row

    def retrieve(
        self,
        *,
        user_id: str,
        instance_id: str,
        target_id: str,
        query: str,
        memory_hit: bool,
        top_k: int,
    ) -> Tuple[List[Tuple[Optional[float], Dict[str, Any]]], Dict[str, Any]]:
        raw_results = self.raw_search(user_id, query)
        filtered = [
            (score, row)
            for score, row in raw_results
            if canonical_id(row.get("metadata", {}).get("instance_id")) != canonical_id(instance_id)
        ]
        debug = {
            "query": query,
            "search_k": self.search_k,
            "raw_result_count": len(raw_results),
            "filtered_same_instance_count": len(raw_results) - len(filtered),
            "raw_results": [
                {
                    "score": score,
                    "memory_id": canonical_id(row.get("memory_id")),
                    "instance_id": row.get("metadata", {}).get("instance_id"),
                    "target_id": canonical_id(row.get("target_id")),
                }
                for score, row in raw_results
            ],
            "memory_hit": memory_hit,
            "gold_inserted": False,
        }
        if memory_hit:
            gold = self.gold_memory(user_id, instance_id, target_id)
            output: List[Tuple[Optional[float], Dict[str, Any]]] = [(None, gold)]
            for score, row in filtered:
                if canonical_id(row.get("memory_id")) == canonical_id(gold.get("memory_id")):
                    continue
                output.append((score, row))
                if len(output) >= top_k:
                    break
            debug["gold_inserted"] = True
            return output[:top_k], debug
        return filtered[:top_k], debug


def build_new_retrieved_memory(
    *,
    previous_execute: Optional[Dict[str, Any]],
    user_id: str,
    instance_id: str,
    path_targets: Sequence[str],
    memory_hits: Sequence[bool],
    searcher: FaissMemorySearcher,
    top_k: int,
) -> Tuple[str, List[Dict[str, Any]]]:
    if not previous_execute or previous_execute.get("type") != "RETRIEVE":
        return "NONE", []
    raw_slot_ids = previous_execute.get("target_slot_ids")
    target_slot_ids = raw_slot_ids if isinstance(raw_slot_ids, list) else []
    if not target_slot_ids:
        return "NONE", []

    slot_to_target = target_id_by_slot(path_targets)
    target_to_slot = slot_id_by_target(path_targets)
    queries = query_parts(previous_execute.get("action"))
    fallback_query = canonical_id(previous_execute.get("action"))
    blocks: List[Dict[str, Any]] = []
    debug_blocks: List[Dict[str, Any]] = []
    hit_by_target = {
        target_id: bool(memory_hits[index])
        for index, target_id in enumerate(path_targets)
        if index < len(memory_hits)
    }

    for index, raw_slot_id in enumerate(target_slot_ids):
        slot_id = canonical_id(raw_slot_id)
        target_id = slot_to_target.get(slot_id)
        if not target_id:
            raise ValueError(f"Cannot map previous retrieve slot_id={slot_id!r} to target_id.")
        query = queries[index] if index < len(queries) else fallback_query
        if not query:
            query = target_id
        scored_memories, debug = searcher.retrieve(
            user_id=user_id,
            instance_id=instance_id,
            target_id=target_id,
            query=query,
            memory_hit=hit_by_target.get(target_id, False),
            top_k=top_k,
        )
        memories = [row for _, row in scored_memories]
        blocks.append(
            {
                "slot_id": target_to_slot[target_id],
                "target_id": target_id,
                "query": query,
                "memories": memories,
            }
        )
        debug["slot_id"] = target_to_slot[target_id]
        debug["target_id"] = target_id
        debug["returned_results"] = [
            {
                "score": score,
                "memory_id": canonical_id(row.get("memory_id")),
                "instance_id": row.get("metadata", {}).get("instance_id"),
                "target_id": canonical_id(row.get("target_id")),
                "forced_gold": score is None,
            }
            for score, row in scored_memories
        ]
        debug["returned_memory_ids"] = [
            canonical_id(row.get("memory_id"))
            for _, row in scored_memories
        ]
        debug_blocks.append(debug)
    return render_retrieved_memory(blocks), debug_blocks


def build_augmented_rollout(
    *,
    row: Dict[str, Any],
    task: str,
    user_profile: str,
    user_id: str,
    target_info: Dict[str, Any],
    path_targets: Sequence[str],
    memory_hits: Sequence[bool],
    searcher: FaissMemorySearcher,
    top_k: int,
    disable_memory_search: bool = False,
) -> List[Dict[str, Any]]:
    rollout = row.get("rollout")
    if not isinstance(rollout, list):
        raise ValueError("Rollout row is missing rollout list.")
    slot_to_target = target_id_by_slot(path_targets)
    active_slots: List[Dict[str, Any]] = []
    dialogue_turns: List[Dict[str, str]] = []
    previous_execute: Optional[Dict[str, Any]] = None
    ask_count = 0
    retrieve_count = 0
    instance_id = canonical_id(row.get("instance_id"))
    path_id = row.get("path_id")
    scenario_id = row.get("scenario_id")
    augmented: List[Dict[str, Any]] = []

    for step_index, step in enumerate(rollout):
        if ask_count + retrieve_count != step_index:
            raise ValueError(
                f"Count invariant failed before step {step_index}: "
                f"ask_count={ask_count}, retrieve_count={retrieve_count}"
            )
        if not isinstance(step, dict):
            raise ValueError(f"Rollout step #{step_index} is not an object.")
        plan = step.get("plan")
        execute = step.get("execute")
        if not isinstance(plan, dict) or not isinstance(execute, dict):
            raise ValueError(f"Rollout step #{step_index} must contain plan and execute.")
        current_slots = plan.get("active_slots")
        if not isinstance(current_slots, list):
            raise ValueError(f"Rollout step #{step_index} plan.active_slots must be a list.")
        for slot in current_slots:
            if isinstance(slot, dict):
                validate_slot_target_alignment(
                    instance_id=instance_id,
                    path_id=path_id,
                    scenario_id=scenario_id,
                    slot=slot,
                    slot_to_target=slot_to_target,
                    target_info=target_info,
                )

        if disable_memory_search:
            if previous_execute and previous_execute.get("type") == "RETRIEVE":
                new_memory = NO_USER_MEMORY
            else:
                new_memory = "NONE"
            retrieved_debug = []
        else:
            new_memory, retrieved_debug = build_new_retrieved_memory(
                previous_execute=previous_execute,
                user_id=user_id,
                instance_id=instance_id,
                path_targets=path_targets,
                memory_hits=memory_hits,
                searcher=searcher,
                top_k=top_k,
            )
        input_obj: Dict[str, Any] = {
            "step_index": step_index,
            "ask_count": ask_count,
            "retrieve_count": retrieve_count,
            "active_slots": copy.deepcopy(active_slots),
            "new_retrieved_memory": new_memory,
            "recent_dialogue": format_recent_dialogue(dialogue_turns),
        }
        if retrieved_debug:
            input_obj["retrieved_memory_debug"] = retrieved_debug

        augmented.append(
            {
                "input": input_obj,
                "output": {
                    "plan": copy.deepcopy(plan),
                    "execute": copy.deepcopy(execute),
                },
            }
        )

        raw_target_slot_ids = execute.get("target_slot_ids")
        target_slot_ids = raw_target_slot_ids if isinstance(raw_target_slot_ids, list) else []
        active_slots = mark_action_checked(current_slots, execute)
        previous_execute = execute if execute.get("type") == "RETRIEVE" else None
        if execute.get("type") == "RETRIEVE":
            retrieve_count += 1
        elif execute.get("type") == "ASK":
            ask_count += 1
            slot_id = canonical_id(target_slot_ids[0]) if target_slot_ids else ""
            target_id = slot_to_target.get(slot_id, "")
            answer_seed = ""
            if target_id:
                answer_seed = canonical_id(
                    target_info["targets_by_id"].get(target_id, {}).get("answer_seed")
                )
            dialogue_turns.append(
                {
                    "slot_id": slot_id,
                    "question": canonical_id(execute.get("action")),
                    "answer": answer_seed,
                }
            )
        elif execute.get("type") == "STOP":
            previous_execute = None
        else:
            raise ValueError(f"Unsupported execute type at step {step_index}: {execute.get('type')!r}")
    return augmented


def normalize_cold_start_rollout(rollout: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    kept: List[Dict[str, Any]] = []
    seen_retrieve = False
    for step in rollout:
        execute_type = step.get("output", {}).get("execute", {}).get("type")
        if execute_type == "RETRIEVE":
            if seen_retrieve:
                continue
            seen_retrieve = True
        kept.append(step)

    ask_count = 0
    retrieve_count = 0
    previous_execute_type: Optional[str] = None
    for step_index, step in enumerate(kept):
        input_obj = step.get("input")
        if isinstance(input_obj, dict):
            input_obj["step_index"] = step_index
            input_obj["ask_count"] = ask_count
            input_obj["retrieve_count"] = retrieve_count
            input_obj["new_retrieved_memory"] = (
                NO_USER_MEMORY if previous_execute_type == "RETRIEVE" else "NONE"
            )
            input_obj.pop("retrieved_memory_debug", None)
        execute_type = step.get("output", {}).get("execute", {}).get("type")
        if execute_type == "ASK":
            ask_count += 1
        elif execute_type == "RETRIEVE":
            retrieve_count += 1
        previous_execute_type = execute_type
    return kept


def build_output_rows_for_row(
    *,
    row: Dict[str, Any],
    targets_by_instance: Dict[str, Dict[str, Any]],
    profiles_by_instance: Dict[str, str],
    trajectories: Dict[str, Dict[int, Dict[str, Any]]],
    searcher: FaissMemorySearcher,
    top_k: int,
) -> List[Dict[str, Any]]:
    instance_id = canonical_id(row.get("instance_id"))
    path_id = row.get("path_id")
    scenario_id = row.get("scenario_id")
    if not instance_id or not isinstance(path_id, int) or not isinstance(scenario_id, int):
        raise ValueError(f"Invalid rollout row ids: {row.get('instance_id')}, {path_id}, {scenario_id}")
    target_info = targets_by_instance.get(instance_id)
    if not target_info:
        raise ValueError(f"Missing target info for instance_id={instance_id}")
    trajectory_path = trajectories.get(instance_id, {}).get(path_id)
    if not trajectory_path:
        raise ValueError(f"Missing trajectory for instance_id={instance_id}, path_id={path_id}")
    scenario = trajectory_path["scenarios"].get(scenario_id)
    if not scenario:
        raise ValueError(
            f"Missing scenario for instance_id={instance_id}, path_id={path_id}, scenario_id={scenario_id}"
        )
    path_targets = trajectory_path["path"]
    memory_hits = scenario.get("memory_hits")
    if not isinstance(memory_hits, list) or len(memory_hits) != len(path_targets):
        raise ValueError(
            f"Invalid memory_hits for instance_id={instance_id}, path_id={path_id}, "
            f"scenario_id={scenario_id}"
        )
    task = canonical_id(target_info.get("task"))
    user_id = canonical_id(target_info.get("user_id"))
    if not task or not user_id:
        raise ValueError(f"Missing task/user_id for instance_id={instance_id}")
    profile = profiles_by_instance.get(instance_id, NO_VALUE_PROFILE)
    variants = [("with_profile", profile, False)]
    if all(not bool(hit) for hit in memory_hits):
        variants.append(("cold_start", NO_VALUE_PROFILE, True))

    output_rows: List[Dict[str, Any]] = []
    for variant_name, variant_profile, disable_memory_search in variants:
        rollout = build_augmented_rollout(
            row=row,
            task=task,
            user_profile=variant_profile,
            user_id=user_id,
            target_info=target_info,
            path_targets=path_targets,
            memory_hits=[bool(hit) for hit in memory_hits],
            searcher=searcher,
            top_k=top_k,
            disable_memory_search=disable_memory_search,
        )
        if disable_memory_search:
            rollout = normalize_cold_start_rollout(rollout)
        output_rows.append(
            {
                "instance_id": maybe_int(instance_id),
                "path_id": path_id,
                "scenario_id": scenario_id,
                "task": task,
                "user_profile": variant_profile,
                "memory_profile_variant": variant_name,
                "rollout": rollout,
            }
        )
    return output_rows


def main() -> None:
    args = parse_args()
    requested = requested_ids(args.instance_ids, args.instance_id)
    rollout_files = rollout_paths(Path(args.rollout_dir), requested, args.sample_k)
    targets_by_instance = load_targets(Path(args.target_dir), requested)
    profiles_by_instance = load_user_profiles(Path(args.memory_file))
    trajectories = load_trajectories(Path(args.trajectory_dir), requested)

    print(f"Selected {len(rollout_files)} rollout files.")
    if args.dry_run:
        row_count = 0
        for rollout_file in rollout_files:
            for _, row in read_jsonl(rollout_file):
                instance_id = canonical_id(row.get("instance_id"))
                path_id = row.get("path_id")
                scenario_id = row.get("scenario_id")
                if not instance_id or instance_id not in targets_by_instance:
                    raise ValueError(f"Missing target info for row in {rollout_file}")
                if not trajectories.get(instance_id, {}).get(path_id, {}).get("scenarios", {}).get(scenario_id):
                    raise ValueError(f"Missing trajectory scenario for row in {rollout_file}")
                row_count += 1
        print(f"Dry run validated {row_count} rollout rows without loading FAISS.")
        return

    searcher = FaissMemorySearcher(
        faiss_dir=Path(args.faiss_dir),
        model_cache_dir=Path(args.model_cache_dir),
        device=args.device,
        search_k=args.search_k,
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: List[Dict[str, Any]] = []
    total_input_rows = 0
    total_output_rows = 0
    total_steps = 0

    for rollout_file in rollout_files:
        output_rows: List[Dict[str, Any]] = []
        input_rows_for_file = 0
        for _, row in read_jsonl(rollout_file):
            built_rows = build_output_rows_for_row(
                row=row,
                targets_by_instance=targets_by_instance,
                profiles_by_instance=profiles_by_instance,
                trajectories=trajectories,
                searcher=searcher,
                top_k=args.top_k,
            )
            input_rows_for_file += 1
            output_rows.extend(built_rows)
        output_path = output_dir / rollout_file.name
        write_jsonl_atomic(output_path, output_rows)
        total_input_rows += input_rows_for_file
        total_output_rows += len(output_rows)
        total_steps += sum(len(row["rollout"]) for row in output_rows)
        summary_rows.append(
            {
                "input_path": str(rollout_file),
                "output_path": str(output_path),
                "input_rows": input_rows_for_file,
                "output_rows": len(output_rows),
            }
        )
        print(f"Wrote {len(output_rows)} rows to {output_path}")

    manifest = {
        "output_dir": str(output_dir.resolve()),
        "input_rows": total_input_rows,
        "output_rows": total_output_rows,
        "total_steps": total_steps,
        "search_k": args.search_k,
        "top_k": args.top_k,
        "faiss_dir": str(Path(args.faiss_dir).resolve()),
        "files": summary_rows,
    }
    write_json_atomic(output_dir / "_input_manifest.json", manifest)
    print(
        f"Done. input_rows={total_input_rows}, output_rows={total_output_rows}, "
        f"total_steps={total_steps}"
    )


if __name__ == "__main__":
    main()
