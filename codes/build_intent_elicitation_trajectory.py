#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import hashlib
import itertools
import math
from collections import deque
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from utils import common
from utils import graph as graph_utils
from utils.paths import package_root


PROJECT_ROOT = package_root()
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data/intent_elicitation_graphs"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data/intent_elicitation_trajectories"
DEFAULT_GRAPH_SIZE_CAP = 20
DEFAULT_MAX_PATHS_PER_RATIO = 5
DEFAULT_PARTIAL_SUBGRAPH_SAMPLES = 8
DEFAULT_SCENARIOS_PER_CONFIG = 1
DEFAULT_RATIOS: Tuple[float, ...] = (0.0, 0.5, 1.0)
DEFAULT_MEMORY_HIT_RATIOS: Tuple[float, ...] = (0.0, 0.25, 0.5)
DEFAULT_LATE_ACTIVATION_RATIOS: Tuple[float, ...] = (0.0, 0.5, 1.0)
DEFAULT_STOP_MODES: Tuple[str, ...] = ("null", "not_null")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build path/scenario/trajectory JSON files from intent elicitation graphs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Directory containing instance graph JSON files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for trajectory JSON outputs and run summary.",
    )
    parser.add_argument(
        "--sample-k",
        type=int,
        default=-1,
        help="Number of files to process; use a negative value for all files.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--graph-size-cap",
        type=int,
        default=DEFAULT_GRAPH_SIZE_CAP,
        help="Maximum node count for any generated subgraph.",
    )
    parser.add_argument(
        "--max-paths-per-ratio",
        type=int,
        default=DEFAULT_MAX_PATHS_PER_RATIO,
        help="Maximum number of kept paths per optional-node ratio.",
    )
    parser.add_argument(
        "--partial-subgraph-samples",
        type=int,
        default=DEFAULT_PARTIAL_SUBGRAPH_SAMPLES,
        help="Number of deterministic partial optional-node subsets to try per instance.",
    )
    parser.add_argument(
        "--scenarios-per-config",
        type=int,
        default=DEFAULT_SCENARIOS_PER_CONFIG,
        help="Number of sampled scenarios per (memory, late, stop) config.",
    )
    return parser.parse_args()


def stable_int(*parts: Any) -> int:
    text = "||".join(str(part) for part in parts)
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16)


def ratio_value(value: float) -> Any:
    if float(value).is_integer():
        return int(value)
    return value


def order_nodes(
    nodes: Iterable[str],
    *,
    priority_rank: Dict[str, int],
    original_rank: Dict[str, int],
    seed_parts: Tuple[Any, ...],
) -> List[str]:
    return sorted(
        nodes,
        key=lambda node_id: (
            priority_rank.get(node_id, len(priority_rank) + len(original_rank)),
            stable_int(*seed_parts, node_id),
            original_rank[node_id],
            node_id,
        ),
    )


def deterministic_pick(
    items: Sequence[Any],
    count: int,
    *,
    seed_parts: Tuple[Any, ...],
) -> List[Any]:
    if count <= 0:
        return []
    ordered = sorted(
        items,
        key=lambda item: (
            stable_int(*seed_parts, item),
            str(item),
        ),
    )
    return list(ordered[:count])


def build_graph_context(payload: Dict[str, Any]) -> Dict[str, Any]:
    graph_obj = payload.get("graph")
    backbone_obj = payload.get("backbone_subgraph")
    if not isinstance(graph_obj, dict) or not isinstance(backbone_obj, dict):
        raise ValueError("Input payload must contain graph and backbone_subgraph objects.")

    graph_nodes = graph_obj.get("nodes")
    backbone_nodes = backbone_obj.get("nodes")
    if not isinstance(graph_nodes, list) or not isinstance(backbone_nodes, list):
        raise ValueError("Graph payload is missing nodes.")

    node_by_id = {node["id"]: node for node in graph_nodes}
    backbone_node_ids = [node["id"] for node in backbone_nodes]
    original_node_ids = [node["id"] for node in graph_nodes]
    original_rank = {node_id: index for index, node_id in enumerate(original_node_ids)}
    adjacency = {node["id"]: list(node["next_node_ids"]) for node in graph_nodes}
    parents_by_id: Dict[str, List[str]] = {node_id: [] for node_id in original_node_ids}
    undirected_neighbors: Dict[str, Set[str]] = {node_id: set() for node_id in original_node_ids}
    for node in graph_nodes:
        source_id = node["id"]
        for child_id in node["next_node_ids"]:
            parents_by_id[child_id].append(source_id)
            undirected_neighbors[source_id].add(child_id)
            undirected_neighbors[child_id].add(source_id)

    return {
        "instance_id": payload.get("instance_id"),
        "graph_nodes": graph_nodes,
        "graph_node_ids": original_node_ids,
        "graph_start_node_ids": list(graph_obj.get("start_node_ids", [])),
        "backbone_node_ids": backbone_node_ids,
        "node_by_id": node_by_id,
        "adjacency": adjacency,
        "parents_by_id": parents_by_id,
        "undirected_neighbors": undirected_neighbors,
        "original_rank": original_rank,
    }


def induced_subgraph(
    node_ids: Iterable[str],
    *,
    node_by_id: Dict[str, Dict[str, Any]],
    original_rank: Dict[str, int],
) -> Dict[str, Any]:
    retained_ids = set(node_ids)
    nodes = []
    for node_id in sorted(retained_ids, key=lambda item: original_rank[item]):
        node = node_by_id[node_id]
        nodes.append(
            {
                "id": node_id,
                "is_essential": bool(node["is_essential"]),
                "can_activate_late": bool(node["can_activate_late"]),
                "next_node_ids": [
                    child_id
                    for child_id in node["next_node_ids"]
                    if child_id in retained_ids
                ],
            }
        )
    graph_utils.assert_dag(nodes)
    return {
        "node_ids": [node["id"] for node in nodes],
        "nodes": nodes,
        "start_node_ids": graph_utils.compute_start_node_ids(nodes),
    }


def enumerate_topological_orders(
    node_ids: Sequence[str],
    adjacency: Dict[str, List[str]],
    *,
    priority_rank: Dict[str, int],
    original_rank: Dict[str, int],
    seed_parts: Tuple[Any, ...],
    limit: int,
) -> List[List[str]]:
    if limit <= 0:
        return []

    indegree = {node_id: 0 for node_id in node_ids}
    filtered_adjacency = {node_id: [] for node_id in node_ids}
    node_id_set = set(node_ids)
    for node_id in node_ids:
        for child_id in adjacency.get(node_id, []):
            if child_id not in node_id_set:
                continue
            filtered_adjacency[node_id].append(child_id)
            indegree[child_id] += 1

    frontier = [node_id for node_id in node_ids if indegree[node_id] == 0]
    results: List[List[str]] = []
    seen_orders: Set[Tuple[str, ...]] = set()

    def dfs(
        order: List[str],
        current_indegree: Dict[str, int],
        current_frontier: List[str],
    ) -> None:
        if len(results) >= limit:
            return
        if len(order) == len(node_ids):
            order_tuple = tuple(order)
            if order_tuple in seen_orders:
                return
            seen_orders.add(order_tuple)
            results.append(list(order))
            return

        ordered_frontier = order_nodes(
            current_frontier,
            priority_rank=priority_rank,
            original_rank=original_rank,
            seed_parts=seed_parts + (len(order),),
        )
        for chosen_id in ordered_frontier:
            if len(results) >= limit:
                return
            next_order = order + [chosen_id]
            next_indegree = dict(current_indegree)
            next_frontier = [node_id for node_id in current_frontier if node_id != chosen_id]
            for child_id in filtered_adjacency[chosen_id]:
                next_indegree[child_id] -= 1
                if next_indegree[child_id] == 0:
                    next_frontier.append(child_id)
            dfs(next_order, next_indegree, next_frontier)

    dfs([], indegree, frontier)
    return results


def enumerate_backbone_orders(context: Dict[str, Any], args: argparse.Namespace) -> List[List[str]]:
    backbone_node_ids = context["backbone_node_ids"]
    original_rank = context["original_rank"]
    limit = max(
        args.max_paths_per_ratio * max(args.partial_subgraph_samples, len(DEFAULT_RATIOS)),
        args.max_paths_per_ratio,
    )
    priority_rank = {node_id: index for index, node_id in enumerate(backbone_node_ids)}
    return enumerate_topological_orders(
        backbone_node_ids,
        context["adjacency"],
        priority_rank=priority_rank,
        original_rank=original_rank,
        seed_parts=("backbone", context["instance_id"], args.seed),
        limit=limit,
    )


def compute_optional_order(
    *,
    backbone_node_ids: Sequence[str],
    optional_node_ids: Sequence[str],
    undirected_neighbors: Dict[str, Set[str]],
    original_rank: Dict[str, int],
    seed_parts: Tuple[Any, ...],
) -> List[str]:
    distances: Dict[str, int] = {}
    queue: deque[Tuple[str, int]] = deque((node_id, 0) for node_id in backbone_node_ids)
    seen: Set[str] = set(backbone_node_ids)
    while queue:
        node_id, depth = queue.popleft()
        for neighbor_id in sorted(undirected_neighbors[node_id], key=lambda item: original_rank[item]):
            if neighbor_id in seen:
                continue
            seen.add(neighbor_id)
            distances[neighbor_id] = depth + 1
            queue.append((neighbor_id, depth + 1))

    return sorted(
        optional_node_ids,
        key=lambda node_id: (
            0 if node_id in distances else 1,
            distances.get(node_id, 10**9),
            stable_int(*seed_parts, node_id),
            original_rank[node_id],
            node_id,
        ),
    )


def build_priority_rank(
    *,
    ordered_node_ids: Sequence[str],
    original_rank: Dict[str, int],
) -> Dict[str, int]:
    priority_rank = {node_id: index for index, node_id in enumerate(ordered_node_ids)}
    offset = len(priority_rank)
    for node_id, rank in sorted(original_rank.items(), key=lambda item: item[1]):
        if node_id not in priority_rank:
            priority_rank[node_id] = offset
            offset += 1
    return priority_rank


def eligible_late_parents(
    node_id: str,
    *,
    path_node_ids: Set[str],
    parents_by_id: Dict[str, List[str]],
) -> List[str]:
    return [
        parent_id
        for parent_id in parents_by_id.get(node_id, [])
        if parent_id in path_node_ids
    ]


def build_paths(context: Dict[str, Any], args: argparse.Namespace) -> List[Dict[str, Any]]:
    optional_node_ids = [
        node_id
        for node_id in context["graph_node_ids"]
        if node_id not in set(context["backbone_node_ids"])
    ]
    backbone_orders = enumerate_backbone_orders(context, args)
    ratio_to_paths: Dict[float, List[List[str]]] = {ratio: [] for ratio in DEFAULT_RATIOS}
    ratio_to_seen: Dict[float, Set[Tuple[str, ...]]] = {ratio: set() for ratio in DEFAULT_RATIOS}
    original_rank = context["original_rank"]
    node_by_id = context["node_by_id"]
    instance_id = context["instance_id"]

    if not backbone_orders:
        raise ValueError(f"No backbone orders were generated for instance_id={instance_id}.")

    def register_paths(ratio: float, candidate_paths: Iterable[List[str]]) -> None:
        for path in candidate_paths:
            if len(ratio_to_paths[ratio]) >= args.max_paths_per_ratio:
                return
            path_tuple = tuple(path)
            if path_tuple in ratio_to_seen[ratio]:
                continue
            ratio_to_seen[ratio].add(path_tuple)
            ratio_to_paths[ratio].append(list(path))

    optional_count_half = int(math.ceil(len(optional_node_ids) * 0.5))

    for backbone_index, backbone_order in enumerate(backbone_orders):
        priority_rank = build_priority_rank(
            ordered_node_ids=backbone_order,
            original_rank=original_rank,
        )

        ratio_zero_subgraph = induced_subgraph(
            context["backbone_node_ids"],
            node_by_id=node_by_id,
            original_rank=original_rank,
        )
        if len(ratio_zero_subgraph["node_ids"]) <= args.graph_size_cap:
            register_paths(
                0.0,
                enumerate_topological_orders(
                    ratio_zero_subgraph["node_ids"],
                    context["adjacency"],
                    priority_rank=priority_rank,
                    original_rank=original_rank,
                    seed_parts=("ratio0", instance_id, args.seed, backbone_index),
                    limit=args.max_paths_per_ratio,
                ),
            )

        if len(ratio_to_paths[0.5]) < args.max_paths_per_ratio:
            for sample_index in range(max(1, args.partial_subgraph_samples)):
                optional_order = compute_optional_order(
                    backbone_node_ids=backbone_order,
                    optional_node_ids=optional_node_ids,
                    undirected_neighbors=context["undirected_neighbors"],
                    original_rank=original_rank,
                    seed_parts=(
                        "ratio0.5",
                        instance_id,
                        args.seed,
                        backbone_index,
                        sample_index,
                    ),
                )
                selected_optional_ids = optional_order[:optional_count_half]
                partial_node_ids = list(context["backbone_node_ids"]) + selected_optional_ids
                subgraph = induced_subgraph(
                    partial_node_ids,
                    node_by_id=node_by_id,
                    original_rank=original_rank,
                )
                if len(subgraph["node_ids"]) > args.graph_size_cap:
                    continue
                ordered_node_ids = list(backbone_order) + [
                    node_id for node_id in optional_order if node_id in set(selected_optional_ids)
                ]
                subgraph_priority_rank = build_priority_rank(
                    ordered_node_ids=ordered_node_ids,
                    original_rank=original_rank,
                )
                register_paths(
                    0.5,
                    enumerate_topological_orders(
                        subgraph["node_ids"],
                        context["adjacency"],
                        priority_rank=subgraph_priority_rank,
                        original_rank=original_rank,
                        seed_parts=(
                            "path",
                            0.5,
                            instance_id,
                            args.seed,
                            backbone_index,
                            sample_index,
                        ),
                        limit=args.max_paths_per_ratio,
                    ),
                )
                if len(ratio_to_paths[0.5]) >= args.max_paths_per_ratio:
                    break

        if len(ratio_to_paths[1.0]) >= args.max_paths_per_ratio:
            continue
        full_node_ids = context["graph_node_ids"]
        if len(full_node_ids) > args.graph_size_cap:
            continue
        optional_order = compute_optional_order(
            backbone_node_ids=backbone_order,
            optional_node_ids=optional_node_ids,
            undirected_neighbors=context["undirected_neighbors"],
            original_rank=original_rank,
            seed_parts=("ratio1", instance_id, args.seed, backbone_index),
        )
        full_priority_rank = build_priority_rank(
            ordered_node_ids=list(backbone_order) + optional_order,
            original_rank=original_rank,
        )
        register_paths(
            1.0,
            enumerate_topological_orders(
                full_node_ids,
                context["adjacency"],
                priority_rank=full_priority_rank,
                original_rank=original_rank,
                seed_parts=("path", 1.0, instance_id, args.seed, backbone_index),
                limit=args.max_paths_per_ratio,
            ),
        )

        if all(len(ratio_to_paths[ratio]) >= args.max_paths_per_ratio for ratio in DEFAULT_RATIOS):
            break

    path_records: List[Dict[str, Any]] = []
    path_id = 1
    for ratio in DEFAULT_RATIOS:
        for path in ratio_to_paths[ratio]:
            path_records.append(
                {
                    "path_id": path_id,
                    "ratio": ratio_value(ratio),
                    "path": path,
                }
            )
            path_id += 1
    return path_records


def build_memory_hits(
    path: Sequence[str],
    *,
    ratio: float,
    seed_parts: Tuple[Any, ...],
) -> List[bool]:
    count = int(round(len(path) * ratio))
    chosen_indices = set(deterministic_pick(list(range(len(path))), count, seed_parts=seed_parts))
    return [index in chosen_indices for index in range(len(path))]


def build_late_activated(
    path: Sequence[str],
    *,
    context: Dict[str, Any],
    ratio: float,
    seed_parts: Tuple[Any, ...],
) -> List[bool]:
    path_node_ids = set(path)
    eligible_indices = []
    for index, node_id in enumerate(path):
        node = context["node_by_id"][node_id]
        if not node["can_activate_late"]:
            continue
        if not eligible_late_parents(
            node_id,
            path_node_ids=path_node_ids,
            parents_by_id=context["parents_by_id"],
        ):
            continue
        eligible_indices.append(index)

    count = int(round(len(eligible_indices) * ratio))
    chosen_indices = set(
        deterministic_pick(eligible_indices, count, seed_parts=seed_parts)
    )
    return [index in chosen_indices for index in range(len(path))]


def build_stop_idx(
    path: Sequence[str],
    *,
    stop_mode: str,
    seed_parts: Tuple[Any, ...],
) -> Optional[int]:
    if stop_mode == "null":
        return None
    valid_indices = list(range(int(math.ceil(len(path) / 2.0)), len(path)))
    if not valid_indices:
        return None
    chosen = deterministic_pick(valid_indices, 1, seed_parts=seed_parts)
    return int(chosen[0]) if chosen else None


def combination_count(total: int, choose: int) -> int:
    if choose < 0 or choose > total:
        return 0
    return math.comb(total, choose)


def ordered_values(
    values: Sequence[Any],
    *,
    seed_parts: Tuple[Any, ...],
) -> List[Any]:
    return sorted(
        values,
        key=lambda value: (
            stable_int(*seed_parts, value),
            value,
        ),
    )


def iter_index_subsets(
    indices: Sequence[int],
    choose: int,
    *,
    seed_parts: Tuple[Any, ...],
) -> Iterable[Tuple[int, ...]]:
    if choose < 0 or choose > len(indices):
        return

    ordered_indices = ordered_values(indices, seed_parts=seed_parts)
    if choose == 0:
        yield ()
        return

    for index_subset in itertools.combinations(ordered_indices, choose):
        yield index_subset


def bool_list_from_indices(length: int, chosen_indices: Iterable[int]) -> List[bool]:
    chosen_index_set = set(chosen_indices)
    return [index in chosen_index_set for index in range(length)]


def iter_stop_candidates(
    path: Sequence[str],
    *,
    stop_mode: str,
    seed_parts: Tuple[Any, ...],
) -> Iterable[Optional[int]]:
    if stop_mode == "null":
        yield None
        return

    valid_indices = list(range(int(math.ceil(len(path) / 2.0)), len(path)))
    for stop_idx in ordered_values(valid_indices, seed_parts=seed_parts):
        yield int(stop_idx)


def eligible_late_indices_for_path(
    path: Sequence[str],
    *,
    context: Dict[str, Any],
) -> List[int]:
    path_node_ids = set(path)
    eligible_indices = []
    for index, node_id in enumerate(path):
        node = context["node_by_id"][node_id]
        if not node["can_activate_late"]:
            continue
        if not eligible_late_parents(
            node_id,
            path_node_ids=path_node_ids,
            parents_by_id=context["parents_by_id"],
        ):
            continue
        eligible_indices.append(index)
    return eligible_indices


def serialize_slots(path: Sequence[str], slots_by_id: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "target_id": node_id,
            "state": slots_by_id[node_id]["state"],
            "source": slots_by_id[node_id]["source"],
        }
        for node_id in path
        if node_id in slots_by_id
    ]


def snapshot_state(
    path: Sequence[str],
    retrieved_memory_target_ids: Sequence[str],
    dialogue_target_ids: Sequence[str],
    slots_by_id: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    return {
        "retrieved_memory_target_ids": list(retrieved_memory_target_ids),
        "dialogue_target_ids": list(dialogue_target_ids),
        "current_target_slots": serialize_slots(path, slots_by_id),
    }


def apply_new_slots(
    slots_by_id: Dict[str, Dict[str, Any]],
    *,
    new_slot_ids: Sequence[str],
) -> None:
    for node_id in new_slot_ids:
        slots_by_id[node_id] = {
            "state": "uncovered",
            "source": None,
        }


def apply_cover_slots(
    slots_by_id: Dict[str, Dict[str, Any]],
    *,
    cover_slot_ids: Sequence[str],
    retrieved_memory_target_ids: Sequence[str],
    dialogue_target_ids: Sequence[str],
) -> None:
    retrieved_memory_target_id_set = set(retrieved_memory_target_ids)
    dialogue_target_id_set = set(dialogue_target_ids)
    for node_id in cover_slot_ids:
        if node_id in dialogue_target_id_set:
            source = "dialogue"
        elif node_id in retrieved_memory_target_id_set:
            source = "episodic_memory"
        else:
            raise ValueError(f"cover_slot_id {node_id} has no known evidence source.")
        slots_by_id[node_id] = {
            "state": "covered",
            "source": source,
        }


def append_unique(values: List[str], new_values: Sequence[str]) -> None:
    existing = set(values)
    for value in new_values:
        if value in existing:
            continue
        values.append(value)
        existing.add(value)


def collect_cover_slot_ids(
    path: Sequence[str],
    *,
    slots_by_id: Dict[str, Dict[str, Any]],
    retrieved_memory_target_ids: Sequence[str],
    dialogue_target_ids: Sequence[str],
) -> List[str]:
    retrieved_memory_target_id_set = set(retrieved_memory_target_ids)
    dialogue_target_id_set = set(dialogue_target_ids)
    return [
        node_id
        for node_id in path
        if node_id in slots_by_id
        and slots_by_id[node_id]["state"] == "uncovered"
        and (
            node_id in retrieved_memory_target_id_set
            or node_id in dialogue_target_id_set
        )
    ]


def build_trajectory(
    path: Sequence[str],
    scenario: Dict[str, Any],
    *,
    context: Dict[str, Any],
) -> List[Dict[str, Any]]:
    path_index = {node_id: index for index, node_id in enumerate(path)}
    path_node_ids = set(path)
    memory_hits = scenario["memory_hits"]
    late_activated = scenario["late_activated"]
    stop_idx = scenario["stop_idx"]

    late_parent_map = {
        node_id: eligible_late_parents(
            node_id,
            path_node_ids=path_node_ids,
            parents_by_id=context["parents_by_id"],
        )
        for node_id in path
    }

    retrieved_memory_target_ids: List[str] = []
    dialogue_target_ids: List[str] = []
    slots_by_id: Dict[str, Dict[str, Any]] = {}
    pending_late_ids = {
        node_id
        for index, node_id in enumerate(path)
        if late_activated[index]
    }
    trajectory: List[Dict[str, Any]] = []

    initial_new_slot_ids = [node_id for index, node_id in enumerate(path) if not late_activated[index]]
    initial_state = snapshot_state(path, retrieved_memory_target_ids, dialogue_target_ids, slots_by_id)
    trajectory.append(
        {
            "state": initial_state,
            "action": {
                "plan": {
                    "new_slot_ids": list(initial_new_slot_ids),
                    "cover_slot_ids": [],
                    "next_target_id": None,
                    "stop": False,
                },
                "execute": {
                    "type": "RETRIEVE",
                    "target_ids": list(initial_new_slot_ids),
                },
            },
        }
    )
    apply_new_slots(slots_by_id, new_slot_ids=initial_new_slot_ids)
    retrieved_from_initial = [
        node_id
        for index, node_id in enumerate(path)
        if node_id in initial_new_slot_ids and memory_hits[index]
    ]
    append_unique(retrieved_memory_target_ids, retrieved_from_initial)

    while True:
        current_state = snapshot_state(
            path,
            retrieved_memory_target_ids,
            dialogue_target_ids,
            slots_by_id,
        )

        new_slot_ids = []
        for node_id in path:
            if node_id not in pending_late_ids:
                continue
            parent_ids = late_parent_map[node_id]
            if any(
                parent_id in slots_by_id and slots_by_id[parent_id]["state"] == "covered"
                for parent_id in parent_ids
            ):
                new_slot_ids.append(node_id)
        for node_id in new_slot_ids:
            pending_late_ids.remove(node_id)

        cover_slot_ids = collect_cover_slot_ids(
            path,
            slots_by_id=slots_by_id,
            retrieved_memory_target_ids=retrieved_memory_target_ids,
            dialogue_target_ids=dialogue_target_ids,
        )

        projected_slots = {node_id: dict(slot) for node_id, slot in slots_by_id.items()}
        apply_new_slots(projected_slots, new_slot_ids=new_slot_ids)
        apply_cover_slots(
            projected_slots,
            cover_slot_ids=cover_slot_ids,
            retrieved_memory_target_ids=retrieved_memory_target_ids,
            dialogue_target_ids=dialogue_target_ids,
        )

        next_target_id = next(
            (
                node_id
                for node_id in path
                if node_id in projected_slots and projected_slots[node_id]["state"] == "uncovered"
            ),
            None,
        )

        should_stop = False
        execute_type = "ASK"
        execute_target_ids: List[str] = []
        if new_slot_ids:
            execute_type = "RETRIEVE"
            execute_target_ids = list(new_slot_ids)
        elif next_target_id is None:
            should_stop = True
            execute_type = "STOP"
        elif stop_idx is not None and path_index[next_target_id] >= stop_idx:
            should_stop = True
            execute_type = "STOP"
        else:
            execute_type = "ASK"
            execute_target_ids = [next_target_id]

        plan_next_target_id = None if execute_type == "STOP" else next_target_id

        trajectory.append(
            {
                "state": current_state,
                "action": {
                    "plan": {
                        "new_slot_ids": list(new_slot_ids),
                        "cover_slot_ids": list(cover_slot_ids),
                        "next_target_id": plan_next_target_id,
                        "stop": should_stop,
                    },
                    "execute": {
                        "type": execute_type,
                        "target_ids": list(execute_target_ids),
                    },
                },
            }
        )

        apply_new_slots(slots_by_id, new_slot_ids=new_slot_ids)
        apply_cover_slots(
            slots_by_id,
            cover_slot_ids=cover_slot_ids,
            retrieved_memory_target_ids=retrieved_memory_target_ids,
            dialogue_target_ids=dialogue_target_ids,
        )

        if execute_type == "STOP":
            break
        if execute_type == "RETRIEVE":
            retrieved_from_execute = [
                node_id
                for node_id in execute_target_ids
                if memory_hits[path_index[node_id]]
            ]
            append_unique(retrieved_memory_target_ids, retrieved_from_execute)
            continue

        asked_node_id = execute_target_ids[0]
        append_unique(dialogue_target_ids, [asked_node_id])

    return trajectory


def generate_scenarios(
    path_record: Dict[str, Any],
    *,
    context: Dict[str, Any],
    args: argparse.Namespace,
) -> List[Dict[str, Any]]:
    path = path_record["path"]
    eligible_late_indices = eligible_late_indices_for_path(path, context=context)
    config_slots = []
    slot_order = 0
    for memory_ratio, late_ratio, stop_mode in itertools.product(
        DEFAULT_MEMORY_HIT_RATIOS,
        DEFAULT_LATE_ACTIVATION_RATIOS,
        DEFAULT_STOP_MODES,
    ):
        for sample_index in range(max(1, args.scenarios_per_config)):
            memory_true_count = int(round(len(path) * memory_ratio))
            late_true_count = int(round(len(eligible_late_indices) * late_ratio))
            stop_candidate_count = 1
            if stop_mode != "null":
                stop_candidate_count = max(0, len(path) - int(math.ceil(len(path) / 2.0)))

            config_slots.append(
                {
                    "order": slot_order,
                    "memory_ratio": memory_ratio,
                    "late_ratio": late_ratio,
                    "stop_mode": stop_mode,
                    "sample_index": sample_index,
                    "memory_true_count": memory_true_count,
                    "late_true_count": late_true_count,
                    "candidate_space_size": (
                        combination_count(len(path), memory_true_count)
                        * combination_count(len(eligible_late_indices), late_true_count)
                        * stop_candidate_count
                    ),
                }
            )
            slot_order += 1

    seen_signatures: Set[Tuple[Tuple[bool, ...], Tuple[bool, ...], Optional[int]]] = set()
    selected_slots: List[Dict[str, Any]] = []

    for config_slot in sorted(
        config_slots,
        key=lambda item: (
            item["candidate_space_size"],
            item["order"],
        ),
    ):
        config_seed = (
                "scenario",
                context["instance_id"],
                args.seed,
                path_record["path_id"],
                config_slot["memory_ratio"],
                config_slot["late_ratio"],
                config_slot["stop_mode"],
                config_slot["sample_index"],
            )
        selected_scenario: Optional[Dict[str, Any]] = None
        for memory_subset in iter_index_subsets(
            list(range(len(path))),
            config_slot["memory_true_count"],
            seed_parts=config_seed + ("memory",),
        ):
            memory_hits = bool_list_from_indices(len(path), memory_subset)
            for late_subset in iter_index_subsets(
                eligible_late_indices,
                config_slot["late_true_count"],
                seed_parts=config_seed + ("late",),
            ):
                late_activated = bool_list_from_indices(len(path), late_subset)
                for stop_idx in iter_stop_candidates(
                    path,
                    stop_mode=config_slot["stop_mode"],
                    seed_parts=config_seed + ("stop",),
                ):
                    signature = (
                        tuple(memory_hits),
                        tuple(late_activated),
                        stop_idx,
                    )
                    if signature in seen_signatures:
                        continue
                    seen_signatures.add(signature)
                    selected_scenario = {
                        "order": config_slot["order"],
                        "memory_hits": memory_hits,
                        "late_activated": late_activated,
                        "stop_idx": stop_idx,
                    }
                    break
                if selected_scenario is not None:
                    break
            if selected_scenario is not None:
                break

        if selected_scenario is not None:
            selected_slots.append(selected_scenario)

    scenarios: List[Dict[str, Any]] = []
    for scenario_id, selected_scenario in enumerate(
        sorted(selected_slots, key=lambda item: item["order"]),
        start=1,
    ):
        scenario = {
            "scenario_id": scenario_id,
            "memory_hits": selected_scenario["memory_hits"],
            "late_activated": selected_scenario["late_activated"],
            "stop_idx": selected_scenario["stop_idx"],
        }
        scenario["trajectory"] = build_trajectory(path, scenario, context=context)
        scenarios.append(scenario)
    return scenarios


def validate_path(
    path: Sequence[str],
    *,
    ratio: Any,
    context: Dict[str, Any],
) -> None:
    if not path:
        raise ValueError(f"ratio={ratio} path must be non-empty.")
    if len(path) != len(set(path)):
        raise ValueError(f"ratio={ratio} path contains duplicate nodes: {path}")
    unknown_ids = [node_id for node_id in path if node_id not in context["node_by_id"]]
    if unknown_ids:
        raise ValueError(f"ratio={ratio} path contains unknown nodes: {unknown_ids}")

    path_index = {node_id: index for index, node_id in enumerate(path)}
    path_node_ids = set(path)
    for node_id in path:
        for child_id in context["adjacency"][node_id]:
            if child_id not in path_node_ids:
                continue
            if path_index[node_id] >= path_index[child_id]:
                raise ValueError(
                    f"ratio={ratio} path violates edge order: {node_id} -> {child_id}"
                )


def validate_scenario(
    path: Sequence[str],
    scenario: Dict[str, Any],
    *,
    context: Dict[str, Any],
) -> None:
    memory_hits = scenario["memory_hits"]
    late_activated = scenario["late_activated"]
    if len(memory_hits) != len(path):
        raise ValueError("memory_hits length must match path length.")
    if len(late_activated) != len(path):
        raise ValueError("late_activated length must match path length.")

    path_node_ids = set(path)
    for index, flag in enumerate(late_activated):
        if not flag:
            continue
        node_id = path[index]
        node = context["node_by_id"][node_id]
        if not node["can_activate_late"]:
            raise ValueError(f"late_activated true on non-late node: {node_id}")
        parent_ids = eligible_late_parents(
            node_id,
            path_node_ids=path_node_ids,
            parents_by_id=context["parents_by_id"],
        )
        if not parent_ids:
            raise ValueError(f"late_activated true on node without eligible parent: {node_id}")

    stop_idx = scenario["stop_idx"]
    if stop_idx is not None:
        min_stop_idx = int(math.ceil(len(path) / 2.0))
        if stop_idx < min_stop_idx or stop_idx >= len(path):
            raise ValueError(
                f"stop_idx={stop_idx} is outside the allowed back half for path length={len(path)}"
            )


def replay_trajectory(
    path: Sequence[str],
    scenario: Dict[str, Any],
    trajectory: Sequence[Dict[str, Any]],
    *,
    context: Dict[str, Any],
) -> None:
    if not trajectory:
        raise ValueError("trajectory must contain at least one step.")

    path_index = {node_id: index for index, node_id in enumerate(path)}
    path_node_ids = set(path)
    memory_hits = scenario["memory_hits"]
    late_activated = scenario["late_activated"]
    stop_idx = scenario["stop_idx"]
    late_parent_map = {
        node_id: eligible_late_parents(
            node_id,
            path_node_ids=path_node_ids,
            parents_by_id=context["parents_by_id"],
        )
        for node_id in path
    }

    retrieved_memory_target_ids: List[str] = []
    dialogue_target_ids: List[str] = []
    slots_by_id: Dict[str, Dict[str, Any]] = {}
    pending_late_ids = {
        node_id
        for index, node_id in enumerate(path)
        if late_activated[index]
    }

    expected_initial_state = snapshot_state(
        path,
        retrieved_memory_target_ids,
        dialogue_target_ids,
        slots_by_id,
    )
    first_step = trajectory[0]
    if first_step["state"] != expected_initial_state:
        raise ValueError("trajectory initial state does not match the empty starting state.")

    for step_index, step in enumerate(trajectory):
        expected_state = snapshot_state(
            path,
            retrieved_memory_target_ids,
            dialogue_target_ids,
            slots_by_id,
        )
        if step["state"] != expected_state:
            raise ValueError(f"trajectory state mismatch at step_index={step_index}")

        action = step["action"]
        plan = action["plan"]
        execute = action["execute"]
        new_slot_ids = list(plan["new_slot_ids"])
        cover_slot_ids = list(plan["cover_slot_ids"])
        next_target_id = plan["next_target_id"]
        should_stop = bool(plan["stop"])

        if step_index == 0:
            expected_new_slot_ids = [
                node_id for index, node_id in enumerate(path) if not late_activated[index]
            ]
            if new_slot_ids != expected_new_slot_ids:
                raise ValueError("initial new_slot_ids do not match non-late path nodes.")
            if cover_slot_ids:
                raise ValueError("initial cover_slot_ids must be empty.")
            if next_target_id is not None:
                raise ValueError("initial next_target_id must be null.")
            if should_stop:
                raise ValueError("initial step cannot stop.")
            if execute["type"] != "RETRIEVE" or list(execute["target_ids"]) != expected_new_slot_ids:
                raise ValueError("initial execute action must retrieve the initial slots.")

            apply_new_slots(slots_by_id, new_slot_ids=new_slot_ids)
            append_unique(
                retrieved_memory_target_ids,
                [
                    node_id
                    for node_id in execute["target_ids"]
                    if memory_hits[path_index[node_id]]
                ],
            )
            continue

        expected_new_slot_ids = []
        for node_id in path:
            if node_id not in pending_late_ids:
                continue
            if any(
                parent_id in slots_by_id and slots_by_id[parent_id]["state"] == "covered"
                for parent_id in late_parent_map[node_id]
            ):
                expected_new_slot_ids.append(node_id)
        if new_slot_ids != expected_new_slot_ids:
            raise ValueError(f"unexpected new_slot_ids at step_index={step_index}")
        for node_id in new_slot_ids:
            pending_late_ids.remove(node_id)

        expected_cover_slot_ids = collect_cover_slot_ids(
            path,
            slots_by_id=slots_by_id,
            retrieved_memory_target_ids=retrieved_memory_target_ids,
            dialogue_target_ids=dialogue_target_ids,
        )
        if cover_slot_ids != expected_cover_slot_ids:
            raise ValueError(f"unexpected cover_slot_ids at step_index={step_index}")

        projected_slots = {node_id: dict(slot) for node_id, slot in slots_by_id.items()}
        apply_new_slots(projected_slots, new_slot_ids=new_slot_ids)
        apply_cover_slots(
            projected_slots,
            cover_slot_ids=cover_slot_ids,
            retrieved_memory_target_ids=retrieved_memory_target_ids,
            dialogue_target_ids=dialogue_target_ids,
        )
        expected_next_target_id = next(
            (
                node_id
                for node_id in path
                if node_id in projected_slots and projected_slots[node_id]["state"] == "uncovered"
            ),
            None,
        )
        if new_slot_ids:
            expected_execute_type = "RETRIEVE"
            expected_execute_target_ids = list(new_slot_ids)
            expected_stop = False
            expected_plan_next_target_id = expected_next_target_id
        elif expected_next_target_id is None:
            expected_execute_type = "STOP"
            expected_execute_target_ids = []
            expected_stop = True
            expected_plan_next_target_id = None
        elif stop_idx is not None and path_index[expected_next_target_id] >= stop_idx:
            expected_execute_type = "STOP"
            expected_execute_target_ids = []
            expected_stop = True
            expected_plan_next_target_id = None
        else:
            expected_execute_type = "ASK"
            expected_execute_target_ids = [expected_next_target_id]
            expected_stop = False
            expected_plan_next_target_id = expected_next_target_id

        if next_target_id != expected_plan_next_target_id:
            raise ValueError(f"unexpected next_target_id at step_index={step_index}")

        if should_stop != expected_stop:
            raise ValueError(f"unexpected plan.stop at step_index={step_index}")
        if execute["type"] != expected_execute_type:
            raise ValueError(f"unexpected execute.type at step_index={step_index}")
        if list(execute["target_ids"]) != expected_execute_target_ids:
            raise ValueError(f"unexpected execute.target_ids at step_index={step_index}")

        apply_new_slots(slots_by_id, new_slot_ids=new_slot_ids)
        apply_cover_slots(
            slots_by_id,
            cover_slot_ids=cover_slot_ids,
            retrieved_memory_target_ids=retrieved_memory_target_ids,
            dialogue_target_ids=dialogue_target_ids,
        )

        if execute["type"] == "STOP":
            if step_index != len(trajectory) - 1:
                raise ValueError("STOP must appear only on the final trajectory step.")
            break
        if execute["type"] == "RETRIEVE":
            append_unique(
                retrieved_memory_target_ids,
                [
                    node_id
                    for node_id in execute["target_ids"]
                    if memory_hits[path_index[node_id]]
                ],
            )
            continue

        asked_node_id = execute["target_ids"][0]
        append_unique(dialogue_target_ids, [asked_node_id])
    else:
        raise ValueError("trajectory must terminate with a STOP step.")


def validate_path_records(path_records: Sequence[Dict[str, Any]], *, context: Dict[str, Any], args: argparse.Namespace) -> None:
    ratio_counts: Dict[Any, int] = {}
    seen_path_tuples: Set[Tuple[Any, Tuple[str, ...]]] = set()
    for path_record in path_records:
        ratio = path_record["ratio"]
        path = path_record["path"]
        validate_path(path, ratio=ratio, context=context)
        ratio_counts[ratio] = ratio_counts.get(ratio, 0) + 1
        if ratio_counts[ratio] > args.max_paths_per_ratio:
            raise ValueError(f"ratio={ratio} exceeds max_paths_per_ratio={args.max_paths_per_ratio}")
        path_key = (ratio, tuple(path))
        if path_key in seen_path_tuples:
            raise ValueError(f"duplicate path found for ratio={ratio}: {path}")
        seen_path_tuples.add(path_key)


def validate_output_payload(output_obj: Dict[str, Any], *, context: Dict[str, Any], args: argparse.Namespace) -> None:
    if output_obj.get("instance_id") != context["instance_id"]:
        raise ValueError("output instance_id does not match input instance_id.")

    path_records = output_obj.get("paths")
    if not isinstance(path_records, list):
        raise ValueError("output paths must be a list.")
    validate_path_records(path_records, context=context, args=args)

    for path_record in path_records:
        path = path_record["path"]
        scenarios = path_record.get("scenarios")
        if not isinstance(scenarios, list):
            raise ValueError("path scenarios must be a list.")
        for scenario in scenarios:
            validate_scenario(path, scenario, context=context)
            replay_trajectory(path, scenario, scenario["trajectory"], context=context)


def result_row(
    *,
    instance_id: Any,
    valid: bool,
    skipped: bool,
    output_path: Path,
    graph_node_count: int,
    path_count: int,
    scenario_count: int,
    trajectory_count: int,
    error: Optional[str],
) -> Dict[str, Any]:
    return {
        "instance_id": instance_id,
        "valid": valid,
        "skipped": skipped,
        "output_path": str(output_path),
        "graph_node_count": graph_node_count,
        "path_count": path_count,
        "scenario_count": scenario_count,
        "trajectory_count": trajectory_count,
        "error": error,
    }


def counts_from_output(path: Path) -> Tuple[int, int, int]:
    output_obj = common.read_json(path)
    paths = output_obj.get("paths")
    if not isinstance(paths, list):
        raise ValueError(f"Existing output is missing a valid paths list: {path}")

    path_count = len(paths)
    scenario_count = 0
    for path_record in paths:
        scenarios = path_record.get("scenarios")
        if not isinstance(scenarios, list):
            raise ValueError(f"Existing output has an invalid scenarios list: {path}")
        scenario_count += len(scenarios)
    trajectory_count = scenario_count
    return path_count, scenario_count, trajectory_count


def build_output_payload(payload: Dict[str, Any], *, context: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    path_records = build_paths(context, args)
    validate_path_records(path_records, context=context, args=args)

    output_paths = []
    for path_record in path_records:
        scenarios = generate_scenarios(path_record, context=context, args=args)
        output_paths.append(
            {
                "path_id": path_record["path_id"],
                "ratio": path_record["ratio"],
                "path": path_record["path"],
                "scenarios": scenarios,
            }
        )

    output_obj = {
        "instance_id": payload.get("instance_id"),
        "seed": args.seed,
        "graph_size_cap": args.graph_size_cap,
        "max_paths_per_ratio": args.max_paths_per_ratio,
        "paths": output_paths,
    }
    validate_output_payload(output_obj, context=context, args=args)
    return output_obj


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir
    output_dir = args.output_dir

    if args.graph_size_cap <= 0:
        raise ValueError("--graph-size-cap must be positive.")
    if args.max_paths_per_ratio <= 0:
        raise ValueError("--max-paths-per-ratio must be positive.")
    if args.partial_subgraph_samples <= 0:
        raise ValueError("--partial-subgraph-samples must be positive.")
    if args.scenarios_per_config <= 0:
        raise ValueError("--scenarios-per-config must be positive.")

    input_paths = common.select_paths(
        common.list_input_paths(input_dir),
        args.sample_k,
        shuffle=False,
        seed=args.seed,
    )

    results: List[Dict[str, Any]] = []
    total = len(input_paths)
    for display_index, input_path in enumerate(input_paths, start=1):
        payload = common.read_json(input_path)
        instance_id = payload.get("instance_id", input_path.stem)
        output_path = output_dir / input_path.name
        if output_path.exists():
            print(f"[{display_index}/{total}] skipping existing trajectory output for {instance_id}")
            try:
                path_count, scenario_count, trajectory_count = counts_from_output(output_path)
                error = None
            except Exception as exc:
                path_count = 0
                scenario_count = 0
                trajectory_count = 0
                error = str(exc)
            results.append(
                result_row(
                    instance_id=instance_id,
                    valid=error is None,
                    skipped=True,
                    output_path=output_path,
                    graph_node_count=int(payload["graph"]["node_cnt"]),
                    path_count=path_count,
                    scenario_count=scenario_count,
                    trajectory_count=trajectory_count,
                    error=error,
                )
            )
            continue

        print(f"[{display_index}/{total}] building trajectories for instance_id={instance_id}")
        try:
            context = build_graph_context(payload)
            output_obj = build_output_payload(payload, context=context, args=args)
            common.write_json(output_path, output_obj)

            path_count = len(output_obj["paths"])
            scenario_count = sum(len(path_record["scenarios"]) for path_record in output_obj["paths"])
            trajectory_count = scenario_count
            results.append(
                result_row(
                    instance_id=instance_id,
                    valid=True,
                    skipped=False,
                    output_path=output_path,
                    graph_node_count=int(payload["graph"]["node_cnt"]),
                    path_count=path_count,
                    scenario_count=scenario_count,
                    trajectory_count=trajectory_count,
                    error=None,
                )
            )
            print(
                f"  saved trajectories: paths={path_count}, scenarios={scenario_count}, "
                f"output={output_path}"
            )
        except Exception as exc:
            error = str(exc)
            results.append(
                result_row(
                    instance_id=instance_id,
                    valid=False,
                    skipped=False,
                    output_path=output_path,
                    graph_node_count=int(payload.get("graph", {}).get("node_cnt", 0)),
                    path_count=0,
                    scenario_count=0,
                    trajectory_count=0,
                    error=error,
                )
            )
            print(f"  failed: {common.clip(error, 240)}")

    summary_path = output_dir / "_trajectory_results.jsonl"
    common.write_jsonl(summary_path, results)
    print(f"Done. Trajectory outputs saved under: {output_dir}")
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
