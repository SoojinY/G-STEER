#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd


TARGET_PREFIX_LABELS = {
    "goal": "goal_alignment",
    "cont": "content_alignment",
    "pres": "presentation_fit",
    "acti": "actionability_practicality",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build deterministic target-level priority DAGs and statistics from "
            "validated elicitation target JSON files."
        )
    )
    parser.add_argument(
        "--input-dir",
        default="/lustre/soojiny/User-DR/data/elicitation_target_valid",
        help="Directory containing validated target JSON files.",
    )
    parser.add_argument(
        "--output-dir",
        default="/lustre/soojiny/User-DR/data/elicitation_target_dag",
        help="Directory where DAGs, CSV stats, and plots will be written.",
    )
    parser.add_argument(
        "--essential-quantile",
        type=float,
        default=0.75,
        help=(
            "Per-file quantile threshold over KEEP target effective_weight. "
            "Targets at or above this threshold are essential."
        ),
    )
    parser.add_argument(
        "--include-discarded-in-dag",
        action="store_true",
        help="Include validation DISCARD targets as optional invalid nodes in DAG outputs.",
    )
    return parser.parse_args()


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(obj, file, ensure_ascii=False, indent=2)


def sorted_json_files(input_dir: Path) -> List[Path]:
    return sorted(
        [path for path in input_dir.glob("*.json") if path.stem.isdigit()],
        key=lambda path: int(path.stem),
    )


def target_prefix(target_id: str) -> str:
    return target_id.split("_", 1)[0][:4]


def criterion_id(target_id: str) -> str:
    return target_id.split("_", 1)[0]


def quantile(values: Iterable[float], q: float) -> float:
    values = list(values)
    if not values:
        return 0.0
    return float(np.quantile(values, q))


def summarize(values: List[float]) -> Dict[str, float]:
    if not values:
        return {
            "min": 0.0,
            "q25": 0.0,
            "median": 0.0,
            "mean": 0.0,
            "q75": 0.0,
            "max": 0.0,
        }
    arr = np.array(values, dtype=float)
    return {
        "min": float(np.min(arr)),
        "q25": float(np.quantile(arr, 0.25)),
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "q75": float(np.quantile(arr, 0.75)),
        "max": float(np.max(arr)),
    }


def choose_parent(node: Dict[str, Any], essential_nodes: List[Dict[str, Any]]) -> Optional[str]:
    if not essential_nodes:
        return None

    same_prefix = [
        candidate
        for candidate in essential_nodes
        if candidate["target_prefix"] == node["target_prefix"]
        and candidate["id"] != node["id"]
    ]
    candidates = same_prefix or [
        candidate for candidate in essential_nodes if candidate["id"] != node["id"]
    ]
    if not candidates:
        return None

    candidates = sorted(
        candidates,
        key=lambda item: (-item["effective_weight"], item["id"]),
    )
    return str(candidates[0]["id"])


def build_dag_for_file(
    source_path: Path,
    obj: Dict[str, Any],
    essential_quantile: float,
    include_discarded: bool,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]:
    targets = obj.get("elicitation_targets", [])
    keep_weights = [
        float(target.get("effective_weight", 0.0) or 0.0)
        for target in targets
        if (target.get("validation") or {}).get("decision") == "KEEP"
    ]
    essential_threshold = quantile(keep_weights, essential_quantile)

    rows: List[Dict[str, Any]] = []
    nodes: List[Dict[str, Any]] = []
    excluded_targets: List[Dict[str, Any]] = []

    for idx, target in enumerate(targets):
        validation = target.get("validation") or {}
        decision = validation.get("decision", "UNKNOWN")
        effective_weight = float(target.get("effective_weight", 0.0) or 0.0)
        is_kept = decision == "KEEP"
        is_essential = is_kept and effective_weight >= essential_threshold
        importance_class = (
            "essential"
            if is_essential
            else "additional"
            if is_kept
            else "discarded"
        )

        target_id = str(target.get("target_id", f"target_{idx + 1}"))
        prefix = target_prefix(target_id)
        row = {
            "source_file": source_path.name,
            "instance_id": obj.get("instance_id"),
            "domain": obj.get("domain"),
            "task_id": obj.get("task_id"),
            "user_id": obj.get("user_id"),
            "target_id": target_id,
            "target_prefix": prefix,
            "dimension": TARGET_PREFIX_LABELS.get(prefix, prefix),
            "criterion_id": criterion_id(target_id),
            "effective_weight": effective_weight,
            "dimension_weight": target.get("dimension_weight"),
            "criterion_weight": target.get("criterion_weight"),
            "validation_decision": decision,
            "discard_type": validation.get("discard_type"),
            "importance_class": importance_class,
            "essential_threshold": essential_threshold,
            "criterion": target.get("criterion"),
            "elicitation_target": target.get("elicitation_target"),
            "question_seed": target.get("question_seed"),
            "answer_seed": target.get("answer_seed"),
        }
        rows.append(row)

        if not is_kept and not include_discarded:
            excluded_targets.append(row)
            continue

        nodes.append(
            {
                "id": target_id,
                "target": target.get("elicitation_target"),
                "criterion": target.get("criterion"),
                "question_seed": target.get("question_seed"),
                "answer_seed": target.get("answer_seed"),
                "effective_weight": effective_weight,
                "dimension_weight": target.get("dimension_weight"),
                "criterion_weight": target.get("criterion_weight"),
                "target_prefix": prefix,
                "dimension": TARGET_PREFIX_LABELS.get(prefix, prefix),
                "validation_decision": decision,
                "discard_type": validation.get("discard_type"),
                "importance_class": importance_class,
                "essential": is_essential,
                "initially_visible": is_essential,
                "activation_condition": "initial" if is_essential else "after_parent_resolved",
                "parents": [],
                "children": [],
                "structural_role": "essential" if is_essential else "optional",
            }
        )

    nodes = sorted(
        nodes,
        key=lambda node: (
            0 if node["importance_class"] == "essential" else 1,
            -node["effective_weight"],
            node["id"],
        ),
    )
    essential_nodes = [node for node in nodes if node["essential"]]
    edges: List[Dict[str, str]] = []

    for node in nodes:
        if node["essential"]:
            continue
        parent_id = choose_parent(node, essential_nodes)
        if parent_id is None:
            node["initially_visible"] = True
            node["activation_condition"] = "initial"
            continue
        node["parents"].append(parent_id)
        edges.append(
            {
                "source": parent_id,
                "target": node["id"],
                "relation": "priority_conditioning",
            }
        )

    node_by_id = {node["id"]: node for node in nodes}
    for edge in edges:
        node_by_id[edge["source"]]["children"].append(edge["target"])

    start_node_ids = [node["id"] for node in nodes if not node["parents"]]

    graph = nx.DiGraph()
    graph.add_nodes_from(node["id"] for node in nodes)
    graph.add_edges_from((edge["source"], edge["target"]) for edge in edges)
    is_dag = nx.is_directed_acyclic_graph(graph)

    dag_obj = {
        "instance_id": obj.get("instance_id"),
        "domain": obj.get("domain"),
        "task_id": obj.get("task_id"),
        "user_id": obj.get("user_id"),
        "task": obj.get("task"),
        "classification_method": {
            "basis": "per_file_keep_target_effective_weight_quantile",
            "essential_quantile": essential_quantile,
            "essential_threshold": essential_threshold,
            "essential_rule": (
                "validation.decision == KEEP and "
                f"effective_weight >= per-file q{int(essential_quantile * 100)}"
            ),
            "additional_rule": (
                "validation.decision == KEEP and effective_weight below threshold"
            ),
            "discarded_targets_in_dag": include_discarded,
        },
        "cdag": {
            "node_cnt": len(nodes),
            "edge_cnt": len(edges),
            "is_dag": is_dag,
            "start_node_ids": start_node_ids,
            "nodes": nodes,
            "edges": edges,
            "graph_notes": [
                "Source files do not contain explicit target-to-target dependencies.",
                "Edges are deterministic priority-conditioning links from high-weight essential targets to lower-weight additional targets.",
                "Additional targets prefer an essential parent with the same target prefix; otherwise they attach to the highest-weight essential target.",
                "DISCARD targets are excluded from the DAG by default and preserved in excluded_targets/statistics.",
            ],
        },
        "excluded_targets": excluded_targets,
    }

    summary = {
        "source_file": source_path.name,
        "instance_id": obj.get("instance_id"),
        "domain": obj.get("domain"),
        "task_id": obj.get("task_id"),
        "user_id": obj.get("user_id"),
        "input_targets": len(targets),
        "dag_nodes": len(nodes),
        "dag_edges": len(edges),
        "is_dag": is_dag,
        "keep_targets": sum(row["validation_decision"] == "KEEP" for row in rows),
        "discard_targets": sum(row["validation_decision"] == "DISCARD" for row in rows),
        "essential_targets": sum(row["importance_class"] == "essential" for row in rows),
        "additional_targets": sum(row["importance_class"] == "additional" for row in rows),
        "essential_threshold": essential_threshold,
        **{f"keep_weight_{key}": value for key, value in summarize(keep_weights).items()},
    }
    return dag_obj, rows, summary


def write_graph_plot(dag_obj: Dict[str, Any], output_path: Path) -> None:
    nodes = dag_obj["cdag"]["nodes"]
    edges = dag_obj["cdag"]["edges"]
    graph = nx.DiGraph()
    graph.add_nodes_from(node["id"] for node in nodes)
    graph.add_edges_from((edge["source"], edge["target"]) for edge in edges)

    essential_ids = {node["id"] for node in nodes if node["essential"]}
    weights = {node["id"]: node["effective_weight"] for node in nodes}
    sorted_nodes = sorted(
        nodes,
        key=lambda node: (
            0 if node["essential"] else 1,
            TARGET_PREFIX_LABELS.get(node["target_prefix"], node["target_prefix"]),
            -node["effective_weight"],
        ),
    )

    pos: Dict[str, Tuple[float, float]] = {}
    layer_groups: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for node in sorted_nodes:
        layer_groups[0 if node["essential"] else 1].append(node)

    for layer, layer_nodes in layer_groups.items():
        for idx, node in enumerate(layer_nodes):
            spread = max(len(layer_nodes) - 1, 1)
            pos[node["id"]] = (layer, -idx / spread)

    fig_height = max(4.5, min(12.0, 0.38 * len(nodes) + 1.5))
    plt.figure(figsize=(11, fig_height))

    node_colors = [
        "#2E7D32" if node_id in essential_ids else "#607D8B"
        for node_id in graph.nodes
    ]
    node_sizes = [
        700 + 900 * (weights.get(node_id, 0.0) / max(weights.values() or [1.0]))
        for node_id in graph.nodes
    ]
    nx.draw_networkx_edges(
        graph,
        pos,
        arrows=True,
        arrowstyle="-|>",
        arrowsize=13,
        edge_color="#9E9E9E",
        width=1.4,
    )
    nx.draw_networkx_nodes(
        graph,
        pos,
        node_color=node_colors,
        node_size=node_sizes,
        edgecolors="#263238",
        linewidths=0.8,
    )
    labels = {
        node["id"]: f"{node['id']}\n{node['effective_weight']:.3f}"
        for node in nodes
    }
    nx.draw_networkx_labels(graph, pos, labels=labels, font_size=8, font_color="white")

    plt.title(
        f"{dag_obj['instance_id']}.json Target Priority DAG "
        f"(green=essential, gray=additional)"
    )
    plt.axis("off")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180)
    plt.close()


def write_plots(target_df: pd.DataFrame, file_df: pd.DataFrame, plot_dir: Path) -> None:
    plot_dir.mkdir(parents=True, exist_ok=True)
    kept = target_df[target_df["validation_decision"] == "KEEP"].copy()

    plt.figure(figsize=(9, 5))
    bins = np.linspace(
        float(target_df["effective_weight"].min()),
        float(target_df["effective_weight"].max()),
        18,
    )
    plt.hist(
        target_df["effective_weight"],
        bins=bins,
        alpha=0.45,
        label="all targets",
        color="#607D8B",
    )
    plt.hist(
        kept["effective_weight"],
        bins=bins,
        alpha=0.65,
        label="KEEP targets",
        color="#2E7D32",
    )
    plt.axvline(
        kept["effective_weight"].median(),
        color="#D32F2F",
        linestyle="--",
        linewidth=1.5,
        label=f"KEEP median={kept['effective_weight'].median():.3f}",
    )
    plt.xlabel("effective_weight")
    plt.ylabel("target count")
    plt.title("Effective Weight Distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_dir / "effective_weight_histogram.png", dpi=180)
    plt.close()

    plt.figure(figsize=(10, 5))
    ordered_files = sorted(kept["source_file"].unique(), key=lambda value: int(value[:-5]))
    data = [
        kept.loc[kept["source_file"] == source_file, "effective_weight"].values
        for source_file in ordered_files
    ]
    plt.boxplot(data, labels=ordered_files, showmeans=True)
    for idx, source_file in enumerate(ordered_files, start=1):
        threshold = float(
            file_df.loc[file_df["source_file"] == source_file, "essential_threshold"].iloc[0]
        )
        plt.scatter(idx, threshold, color="#D32F2F", marker="D", s=32, zorder=3)
    plt.xlabel("source file")
    plt.ylabel("KEEP target effective_weight")
    plt.title("Per-file KEEP Weight Distribution (red diamond = essential threshold)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(plot_dir / "per_file_weight_boxplot.png", dpi=180)
    plt.close()

    count_cols = ["essential_targets", "additional_targets", "discard_targets"]
    counts = file_df.set_index("source_file")[count_cols].loc[
        sorted(file_df["source_file"], key=lambda value: int(value[:-5]))
    ]
    plt.figure(figsize=(10, 5))
    bottom = np.zeros(len(counts))
    colors = {
        "essential_targets": "#2E7D32",
        "additional_targets": "#607D8B",
        "discard_targets": "#BDBDBD",
    }
    labels = {
        "essential_targets": "essential",
        "additional_targets": "additional",
        "discard_targets": "discarded",
    }
    x = np.arange(len(counts))
    for col in count_cols:
        plt.bar(x, counts[col].values, bottom=bottom, color=colors[col], label=labels[col])
        bottom += counts[col].values
    plt.xticks(x, counts.index, rotation=45)
    plt.ylabel("target count")
    plt.title("Target Class Counts by File")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_dir / "target_class_counts_by_file.png", dpi=180)
    plt.close()

    plt.figure(figsize=(8, 5))
    cross = pd.crosstab(kept["dimension"], kept["importance_class"])
    cross = cross.reindex(sorted(cross.index))
    cross.plot(kind="bar", stacked=True, color=["#607D8B", "#2E7D32"], ax=plt.gca())
    plt.xlabel("target dimension")
    plt.ylabel("KEEP target count")
    plt.title("Essential vs Additional Targets by Dimension")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(plot_dir / "importance_by_dimension.png", dpi=180)
    plt.close()


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    graph_dir = output_dir / "graphs"
    plot_dir = output_dir / "plots"

    all_rows: List[Dict[str, Any]] = []
    file_summaries: List[Dict[str, Any]] = []

    for source_path in sorted_json_files(input_dir):
        obj = read_json(source_path)
        dag_obj, rows, summary = build_dag_for_file(
            source_path,
            obj,
            essential_quantile=args.essential_quantile,
            include_discarded=args.include_discarded_in_dag,
        )
        write_json(graph_dir / source_path.name, dag_obj)
        write_graph_plot(dag_obj, plot_dir / "graphs" / f"{source_path.stem}.png")
        all_rows.extend(rows)
        file_summaries.append(summary)

    target_df = pd.DataFrame(all_rows)
    file_df = pd.DataFrame(file_summaries)
    output_dir.mkdir(parents=True, exist_ok=True)
    target_df.to_csv(output_dir / "target_stats.csv", index=False)
    file_df.to_csv(output_dir / "file_summary.csv", index=False)
    write_plots(target_df, file_df, plot_dir)

    overall = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "files": int(file_df.shape[0]),
        "targets": int(target_df.shape[0]),
        "keep_targets": int((target_df["validation_decision"] == "KEEP").sum()),
        "discard_targets": int((target_df["validation_decision"] == "DISCARD").sum()),
        "essential_targets": int((target_df["importance_class"] == "essential").sum()),
        "additional_targets": int((target_df["importance_class"] == "additional").sum()),
        "discard_type_counts": Counter(
            target_df.loc[target_df["discard_type"].notna(), "discard_type"]
        ),
        "weight_summary_all": summarize(target_df["effective_weight"].astype(float).tolist()),
        "weight_summary_keep": summarize(
            target_df.loc[
                target_df["validation_decision"] == "KEEP", "effective_weight"
            ]
            .astype(float)
            .tolist()
        ),
        "plots": sorted(str(path.relative_to(output_dir)) for path in plot_dir.rglob("*.png")),
    }
    overall["discard_type_counts"] = dict(overall["discard_type_counts"])
    write_json(output_dir / "overall_summary.json", overall)

    print(json.dumps(overall, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
