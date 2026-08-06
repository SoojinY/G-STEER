#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from collections import deque
from typing import Any, Dict, List, Optional, Set


def assert_dag(nodes: List[Dict[str, Any]]) -> None:
    node_ids = [node["id"] for node in nodes]
    indegree = {node_id: 0 for node_id in node_ids}
    adjacency = {node["id"]: list(node["next_node_ids"]) for node in nodes}

    for source_id, child_ids in adjacency.items():
        for child_id in child_ids:
            if child_id not in indegree:
                raise ValueError(f"Unknown child id in graph: {source_id} -> {child_id}")
            indegree[child_id] += 1

    queue = deque([node_id for node_id in node_ids if indegree[node_id] == 0])
    visited_count = 0
    while queue:
        node_id = queue.popleft()
        visited_count += 1
        for child_id in adjacency[node_id]:
            indegree[child_id] -= 1
            if indegree[child_id] == 0:
                queue.append(child_id)

    if visited_count != len(node_ids):
        cycle_nodes = sorted(node_id for node_id, degree in indegree.items() if degree > 0)
        raise ValueError(f"Graph must be a DAG; cycle detected around: {cycle_nodes}")


def compute_start_node_ids(nodes: List[Dict[str, Any]]) -> List[str]:
    incoming_ids: Set[str] = set()
    for node in nodes:
        incoming_ids.update(node["next_node_ids"])
    return [node["id"] for node in nodes if node["id"] not in incoming_ids]


def build_backbone_subgraph(nodes: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    essential_ids = {
        node["id"]
        for node in nodes
        if node.get("is_essential") is True
    }
    if not essential_ids:
        return None

    parents_by_id: Dict[str, Set[str]] = {node["id"]: set() for node in nodes}
    for node in nodes:
        source_id = node["id"]
        for child_id in node["next_node_ids"]:
            parents_by_id.setdefault(child_id, set()).add(source_id)

    retained_ids: Set[str] = set()
    stack = list(essential_ids)
    while stack:
        node_id = stack.pop()
        if node_id in retained_ids:
            continue
        retained_ids.add(node_id)
        stack.extend(parents_by_id.get(node_id, set()) - retained_ids)

    retained_nodes: List[Dict[str, Any]] = []
    for node in nodes:
        if node["id"] not in retained_ids:
            continue
        retained_node = dict(node)
        retained_node["next_node_ids"] = [
            child_id
            for child_id in node["next_node_ids"]
            if child_id in retained_ids
        ]
        retained_nodes.append(retained_node)

    assert_dag(retained_nodes)
    return {
        "node_cnt": len(retained_nodes),
        "start_node_ids": compute_start_node_ids(retained_nodes),
        "nodes": retained_nodes,
    }


def build_graph_payload(
    source_payload: Dict[str, Any],
    nodes: List[Dict[str, Any]],
    *,
    include_backbone_subgraph: bool = False,
) -> Dict[str, Any]:
    assert_dag(nodes)
    output = {
        "instance_id": source_payload.get("instance_id"),
        "domain": source_payload.get("domain"),
        "task_id": source_payload.get("task_id"),
        "user_id": source_payload.get("user_id"),
        "task": source_payload.get("task"),
        "graph": {
            "node_cnt": len(nodes),
            "start_node_ids": compute_start_node_ids(nodes),
            "nodes": nodes,
        },
    }
    if include_backbone_subgraph:
        output["backbone_subgraph"] = build_backbone_subgraph(nodes)
    return output

