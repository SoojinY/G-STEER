#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
import importlib
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from utils.paths import package_root


PROJECT_ROOT = package_root()
DEFAULT_NEEDS_DIR = str(PROJECT_ROOT / "examples/coverage/user_needs")
DEFAULT_TARGETS_DIR = str(PROJECT_ROOT / "examples/coverage/targets")
DEFAULT_MODEL_PATH = "sentence-transformers/all-mpnet-base-v2"
DEFAULT_OUTPUT_SUBDIR = "coverage_eval_all_mpnet"
DEFAULT_THRESHOLDS = [0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
DEFAULT_PRIMARY_THRESHOLD = 0.55
DEFAULT_TEXT_FORMAT = "labeled_newline"
DEFAULT_SPLIT_CSVS = [
    str(PROJECT_ROOT / "splits/test_split_id_balanced.csv"),
]


TARGET_MATCH_FIELDS = [
    "source_stem",
    "source_file",
    "line_number",
    "instance_id",
    "user_id",
    "task_id",
    "split_group",
    "split_type",
    "split_source",
    "target_index",
    "target_id",
    "effective_weight",
    "is_essential",
    "elicitation_target",
    "selection_reason",
    "target_text",
    "max_similarity",
    "best_need_index",
    "best_need",
    "best_evidence_span",
    "best_need_text",
    "covered_at_primary_threshold",
]

NEED_MATCH_FIELDS = [
    "source_stem",
    "source_file",
    "line_number",
    "instance_id",
    "user_id",
    "task_id",
    "split_group",
    "split_type",
    "split_source",
    "need_index",
    "need",
    "evidence_span",
    "need_text",
    "max_similarity",
    "best_target_index",
    "best_target_id",
    "best_elicitation_target",
    "best_selection_reason",
    "best_target_text",
    "matched_at_primary_threshold",
]

METRIC_FIELDS = [
    "source_stem",
    "source_file",
    "instance_id",
    "threshold",
    "target_count",
    "need_count",
    "covered_target_count",
    "matched_need_count",
    "target_weight_total",
    "covered_target_weight",
    "recall",
    "weighted_coverage",
    "precision",
    "f1",
    "soft_target_coverage",
    "soft_weighted_target_coverage",
    "soft_need_precision",
]

SKIPPED_FIELDS = [
    "source_stem",
    "source_file",
    "line_number",
    "instance_id",
    "user_id",
    "task_id",
    "split_group",
    "split_type",
    "split_source",
    "reason",
]

SPLIT_METRIC_FIELDS = [
    "source_stem",
    "source_file",
    "split_scope",
    "split_group",
    "instance_count",
    "threshold",
    "target_count",
    "need_count",
    "covered_target_count",
    "matched_need_count",
    "target_weight_total",
    "covered_target_weight",
    "recall",
    "weighted_coverage",
    "precision",
    "f1",
    "soft_target_coverage",
    "soft_weighted_target_coverage",
    "soft_need_precision",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate user-need coverage of valid elicitation targets using "
            "SentenceTransformer cosine similarity."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--needs-dir", default=DEFAULT_NEEDS_DIR)
    parser.add_argument("--targets-dir", default=DEFAULT_TARGETS_DIR)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Defaults to <needs-dir>/coverage_eval_all_mpnet.",
    )
    parser.add_argument("--thresholds", nargs="+", type=float, default=DEFAULT_THRESHOLDS)
    parser.add_argument("--primary-threshold", type=float, default=DEFAULT_PRIMARY_THRESHOLD)
    parser.add_argument(
        "--text-format",
        choices=["labeled_newline", "colon"],
        default=DEFAULT_TEXT_FORMAT,
        help=(
            "Embedding input text format. labeled_newline uses "
            "'Need: ...\\nEvidence: ...' and 'Elicitation target: ...\\nSelection reason: ...'. "
            "colon uses '{need}: {evidence_span}' and "
            "'{elicitation_target}: {selection_reason}'."
        ),
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default=None, help="SentenceTransformer device, e.g. cuda:0 or cpu.")
    parser.add_argument(
        "--max-files",
        type=int,
        default=-1,
        help="Evaluate only the first N *_user_needs.jsonl files; negative means all.",
    )
    parser.add_argument(
        "--max-instances",
        type=int,
        default=-1,
        help="Evaluate only the first N rows per needs file; negative means all.",
    )
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument(
        "--split-csv",
        action="append",
        default=[],
        help=(
            "Split metadata CSV with columns instance id, user id, task id, split type. "
            "Can be repeated. When provided, writes metrics_by_split.csv."
        ),
    )
    return parser.parse_args()


def import_required(module_name: str, install_hint: str) -> Any:
    try:
        return importlib.import_module(module_name)
    except Exception as exc:
        raise RuntimeError(
            f"Missing dependency {module_name!r}. Install it first, for example:\n"
            f"  {install_hint}"
        ) from exc


def resolve_sentence_transformer_model_path(model_path: str) -> str:
    path = Path(model_path)
    if not path.exists() or not path.is_dir():
        return model_path
    if (path / "modules.json").exists() or (path / "config_sentence_transformers.json").exists():
        return str(path)

    ref_path = path / "refs" / "main"
    snapshots_dir = path / "snapshots"
    if ref_path.exists():
        revision = ref_path.read_text(encoding="utf-8").strip()
        snapshot_path = snapshots_dir / revision
        if revision and snapshot_path.exists():
            return str(snapshot_path)

    if snapshots_dir.exists():
        snapshots = sorted(child for child in snapshots_dir.iterdir() if child.is_dir())
        if snapshots:
            return str(snapshots[-1])

    return model_path


def canonical_id(value: Any) -> str:
    return str(value).strip()


def numeric_path_sort_key(path: Path) -> Tuple[int, Any]:
    try:
        return (0, int(path.stem))
    except ValueError:
        return (1, path.name)


def read_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return data


def iter_jsonl(path: Path) -> Iterable[Tuple[int, Dict[str, Any]]]:
    with open(path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSONL row in {path}:{line_number}: "
                    f"{exc.msg} at column {exc.colno}"
                ) from exc
            if not isinstance(row, dict):
                raise ValueError(f"JSONL row must be an object: {path}:{line_number}")
            yield line_number, row


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def normalize_split_group(value: Any) -> str:
    text = clean_text(value).lower().replace("_", " ")
    if text == "task unseen":
        return "task_unseen"
    if text == "user unseen":
        return "user_unseen"
    if text in {"seen", "both"}:
        return text
    if not text:
        return "unknown"
    return text.replace(" ", "_")


def normalized_csv_row(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        clean_text(key).lower().replace("_", " "): value
        for key, value in row.items()
    }


def load_split_metadata(split_csv_paths: Sequence[Path]) -> Dict[str, Dict[str, str]]:
    split_by_instance: Dict[str, Dict[str, str]] = {}
    for path in split_csv_paths:
        if not path.exists():
            raise FileNotFoundError(f"Split CSV does not exist: {path}")
        with open(path, "r", encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            for raw_row in reader:
                row = normalized_csv_row(raw_row)
                instance_id = canonical_id(
                    row.get("instance id") or row.get("instance")
                )
                if not instance_id:
                    continue
                split_type = clean_text(row.get("split type") or row.get("split"))
                metadata = {
                    "user_id": clean_text(row.get("user id") or row.get("user")),
                    "task_id": clean_text(row.get("task id") or row.get("task")),
                    "split_type": split_type,
                    "split_group": normalize_split_group(split_type),
                    "split_source": str(path),
                }
                existing = split_by_instance.get(instance_id)
                if existing is not None and existing != metadata:
                    raise ValueError(
                        "Conflicting split metadata for instance "
                        f"{instance_id}: {existing} vs {metadata}"
                    )
                split_by_instance[instance_id] = metadata
    return split_by_instance


def split_metadata_for_row(
    row: Dict[str, Any],
    split_by_instance: Dict[str, Dict[str, str]],
) -> Dict[str, str]:
    instance_id = canonical_id(row.get("instance_id"))
    metadata = dict(split_by_instance.get(instance_id) or {})
    if not metadata and split_by_instance:
        metadata = {
            "user_id": "",
            "task_id": "",
            "split_type": "",
            "split_group": "unknown",
            "split_source": "",
        }
    elif not metadata:
        metadata = {
            "user_id": "",
            "task_id": "",
            "split_type": "",
            "split_group": "",
            "split_source": "",
        }
    if not metadata.get("user_id"):
        metadata["user_id"] = clean_text(row.get("user_id"))
    if not metadata.get("task_id"):
        metadata["task_id"] = clean_text(row.get("task_id"))
    return metadata


def split_metadata_for_instance(
    instance_id: str,
    split_by_instance: Dict[str, Dict[str, str]],
) -> Dict[str, str]:
    return split_metadata_for_row({"instance_id": instance_id}, split_by_instance)


def target_text(target: Dict[str, Any], text_format: str) -> str:
    elicitation_target = clean_text(target.get("elicitation_target"))
    selection_reason = clean_text(target.get("selection_reason"))
    if text_format == "colon":
        return f"{elicitation_target}: {selection_reason}"
    return (
        f"Elicitation target: {elicitation_target}\n"
        f"Selection reason: {selection_reason}"
    )


def need_text(need: Dict[str, Any], text_format: str) -> str:
    need_text_value = clean_text(need.get("need"))
    evidence_span = clean_text(need.get("evidence_span"))
    if text_format == "colon":
        return f"{need_text_value}: {evidence_span}"
    return (
        f"Need: {need_text_value}\n"
        f"Evidence: {evidence_span}"
    )


def target_weight(target: Dict[str, Any]) -> float:
    value = target.get("effective_weight", 1.0)
    try:
        weight = float(value)
    except (TypeError, ValueError):
        weight = 1.0
    if not math.isfinite(weight):
        return 1.0
    return weight


def is_valid_target(target: Dict[str, Any]) -> bool:
    validation = target.get("validation")
    if not isinstance(validation, dict):
        return False
    return validation.get("decision") == "KEEP"


def load_valid_targets(targets_dir: Path, text_format: str) -> Dict[str, List[Dict[str, Any]]]:
    if not targets_dir.exists():
        raise FileNotFoundError(f"Targets directory does not exist: {targets_dir}")

    targets_by_instance: Dict[str, List[Dict[str, Any]]] = {}
    for path in sorted(targets_dir.glob("*.json"), key=numeric_path_sort_key):
        data = read_json(path)
        instance_id = canonical_id(data.get("instance_id") or path.stem)
        raw_targets = data.get("elicitation_targets")
        if not isinstance(raw_targets, list):
            raise ValueError(f"{path} is missing list field elicitation_targets.")

        valid_targets: List[Dict[str, Any]] = []
        for index, target in enumerate(raw_targets):
            if not isinstance(target, dict) or not is_valid_target(target):
                continue
            copied = dict(target)
            copied["_source_target_file"] = str(path)
            copied["_target_index"] = index
            copied["_target_text"] = target_text(copied, text_format)
            copied["_effective_weight"] = target_weight(copied)
            valid_targets.append(copied)
        targets_by_instance[instance_id] = valid_targets
    return targets_by_instance


def select_need_files(needs_dir: Path, max_files: int) -> List[Path]:
    if not needs_dir.exists():
        raise FileNotFoundError(f"Needs directory does not exist: {needs_dir}")
    files = sorted(path for path in needs_dir.glob("*_user_needs.jsonl") if path.is_file())
    if max_files >= 0:
        files = files[:max_files]
    if not files:
        raise ValueError(f"No *_user_needs.jsonl files found in {needs_dir}.")
    return files


class Embedder:
    def __init__(self, model_path: str, batch_size: int, device: Optional[str]) -> None:
        sentence_transformers = import_required(
            "sentence_transformers",
            "conda install -n iprag310 sentence-transformers",
        )
        model_path = resolve_sentence_transformer_model_path(model_path)
        print(f"Loading SentenceTransformer model from: {model_path}", flush=True)
        if device:
            self.model = sentence_transformers.SentenceTransformer(model_path, device=device)
        else:
            self.model = sentence_transformers.SentenceTransformer(model_path)
        self.batch_size = batch_size
        self.cache: Dict[str, Any] = {}
        self.numpy = import_required("numpy", "conda install -n iprag310 numpy")

    def encode(self, texts: Sequence[str]) -> Any:
        missing = [text for text in dict.fromkeys(texts) if text not in self.cache]
        if missing:
            embeddings = self.model.encode(
                missing,
                batch_size=self.batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=len(missing) >= self.batch_size,
            )
            for text, embedding in zip(missing, embeddings):
                self.cache[text] = embedding
        return self.numpy.asarray([self.cache[text] for text in texts], dtype="float32")


def finite_or_none(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def score_for_threshold(row: Dict[str, Any]) -> float:
    value = finite_or_none(row.get("max_similarity"))
    if value is None:
        return float("-inf")
    return value


def score_for_mean(row: Dict[str, Any]) -> float:
    value = finite_or_none(row.get("max_similarity"))
    if value is None:
        return 0.0
    return value


def safe_div(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return float("nan")
    return numerator / denominator


def f1_score(precision: float, recall: float) -> float:
    if not math.isfinite(precision) or not math.isfinite(recall):
        return float("nan")
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def weighted_mean(rows: Sequence[Dict[str, Any]]) -> float:
    total_weight = sum(float(row.get("effective_weight") or 0.0) for row in rows)
    if total_weight == 0:
        return float("nan")
    weighted_total = sum(
        float(row.get("effective_weight") or 0.0) * score_for_mean(row)
        for row in rows
    )
    return weighted_total / total_weight


def mean_score(rows: Sequence[Dict[str, Any]]) -> float:
    if not rows:
        return float("nan")
    return sum(score_for_mean(row) for row in rows) / len(rows)


def compute_metric_rows(
    *,
    source_stem: str,
    source_file: str,
    instance_id: str,
    target_rows: Sequence[Dict[str, Any]],
    need_rows: Sequence[Dict[str, Any]],
    thresholds: Sequence[float],
) -> List[Dict[str, Any]]:
    target_count = len(target_rows)
    need_count = len(need_rows)
    target_weight_total = sum(float(row.get("effective_weight") or 0.0) for row in target_rows)
    rows: List[Dict[str, Any]] = []

    for threshold in thresholds:
        covered_targets = [
            row for row in target_rows if score_for_threshold(row) >= threshold
        ]
        matched_needs = [
            row for row in need_rows if score_for_threshold(row) >= threshold
        ]
        covered_target_weight = sum(
            float(row.get("effective_weight") or 0.0) for row in covered_targets
        )
        recall = safe_div(len(covered_targets), target_count)
        precision = safe_div(len(matched_needs), need_count)
        rows.append(
            {
                "source_stem": source_stem,
                "source_file": source_file,
                "instance_id": instance_id,
                "threshold": threshold,
                "target_count": target_count,
                "need_count": need_count,
                "covered_target_count": len(covered_targets),
                "matched_need_count": len(matched_needs),
                "target_weight_total": target_weight_total,
                "covered_target_weight": covered_target_weight,
                "recall": recall,
                "weighted_coverage": safe_div(covered_target_weight, target_weight_total),
                "precision": precision,
                "f1": f1_score(precision, recall),
                "soft_target_coverage": mean_score(target_rows),
                "soft_weighted_target_coverage": weighted_mean(target_rows),
                "soft_need_precision": mean_score(need_rows),
            }
        )
    return rows


def evaluate_instance(
    *,
    embedder: Embedder,
    source_path: Path,
    line_number: int,
    row: Dict[str, Any],
    targets: Sequence[Dict[str, Any]],
    text_format: str,
    primary_threshold: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    numpy = embedder.numpy
    source_stem = source_path.stem
    instance_id = canonical_id(row.get("instance_id"))
    raw_needs = row.get("user_needs")
    if not isinstance(raw_needs, list):
        raise ValueError(f"{source_path}:{line_number} is missing list field user_needs.")

    needs = [need for need in raw_needs if isinstance(need, dict)]
    target_texts = [clean_text(target.get("_target_text")) for target in targets]
    need_texts = [need_text(need, text_format) for need in needs]

    target_rows: List[Dict[str, Any]] = []
    need_rows: List[Dict[str, Any]] = []

    if target_texts and need_texts:
        target_embeddings = embedder.encode(target_texts)
        need_embeddings = embedder.encode(need_texts)
        similarities = numpy.matmul(target_embeddings, need_embeddings.T)
        target_best_indices = similarities.argmax(axis=1)
        target_max_scores = similarities.max(axis=1)
        need_best_indices = similarities.argmax(axis=0)
        need_max_scores = similarities.max(axis=0)
    else:
        similarities = None
        target_best_indices = []
        target_max_scores = []
        need_best_indices = []
        need_max_scores = []

    for target_position, target in enumerate(targets):
        max_similarity: Optional[float] = None
        best_need_index: Optional[int] = None
        best_need: Dict[str, Any] = {}
        best_need_text = ""
        if similarities is not None:
            best_need_index = int(target_best_indices[target_position])
            max_similarity = float(target_max_scores[target_position])
            best_need = needs[best_need_index]
            best_need_text = need_texts[best_need_index]
        target_rows.append(
            {
                "source_stem": source_stem,
                "source_file": str(source_path),
                "line_number": line_number,
                "instance_id": instance_id,
                "target_index": target.get("_target_index"),
                "target_id": clean_text(target.get("target_id")),
                "effective_weight": float(target.get("_effective_weight") or 0.0),
                "is_essential": clean_text(
                    (target.get("validation") or {}).get("is_essential")
                    if isinstance(target.get("validation"), dict)
                    else ""
                ),
                "elicitation_target": clean_text(target.get("elicitation_target")),
                "selection_reason": clean_text(target.get("selection_reason")),
                "target_text": clean_text(target.get("_target_text")),
                "max_similarity": max_similarity,
                "best_need_index": best_need_index,
                "best_need": clean_text(best_need.get("need")),
                "best_evidence_span": clean_text(best_need.get("evidence_span")),
                "best_need_text": best_need_text,
                "covered_at_primary_threshold": (
                    max_similarity is not None and max_similarity >= primary_threshold
                ),
            }
        )

    for need_position, need in enumerate(needs):
        max_similarity = None
        best_target_index = None
        best_target: Dict[str, Any] = {}
        best_target_text = ""
        if similarities is not None:
            best_target_index = int(need_best_indices[need_position])
            max_similarity = float(need_max_scores[need_position])
            best_target = targets[best_target_index]
            best_target_text = target_texts[best_target_index]
        need_rows.append(
            {
                "source_stem": source_stem,
                "source_file": str(source_path),
                "line_number": line_number,
                "instance_id": instance_id,
                "need_index": need_position,
                "need": clean_text(need.get("need")),
                "evidence_span": clean_text(need.get("evidence_span")),
                "need_text": need_texts[need_position],
                "max_similarity": max_similarity,
                "best_target_index": best_target.get("_target_index")
                if best_target
                else None,
                "best_target_id": clean_text(best_target.get("target_id")),
                "best_elicitation_target": clean_text(best_target.get("elicitation_target")),
                "best_selection_reason": clean_text(best_target.get("selection_reason")),
                "best_target_text": best_target_text,
                "matched_at_primary_threshold": (
                    max_similarity is not None and max_similarity >= primary_threshold
                ),
            }
        )

    return target_rows, need_rows


def fmt_value(value: Any) -> Any:
    if isinstance(value, float):
        if not math.isfinite(value):
            return ""
        return f"{value:.6f}"
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return value


def write_csv(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: fmt_value(row.get(field)) for field in fieldnames})


def grouped_metric_rows(
    *,
    target_rows: Sequence[Dict[str, Any]],
    need_rows: Sequence[Dict[str, Any]],
    thresholds: Sequence[float],
    group_key: str,
) -> List[Dict[str, Any]]:
    keys = sorted({row[group_key] for row in target_rows} | {row[group_key] for row in need_rows})
    metric_rows: List[Dict[str, Any]] = []
    for key in keys:
        group_targets = [row for row in target_rows if row[group_key] == key]
        group_needs = [row for row in need_rows if row[group_key] == key]
        first = group_targets[0] if group_targets else group_needs[0]
        metric_rows.extend(
            compute_metric_rows(
                source_stem=first.get("source_stem", ""),
                source_file=first.get("source_file", ""),
                instance_id=key if group_key == "instance_id" else "",
                target_rows=group_targets,
                need_rows=group_needs,
                thresholds=thresholds,
            )
        )
    return metric_rows


def file_metric_rows(
    *,
    target_rows: Sequence[Dict[str, Any]],
    need_rows: Sequence[Dict[str, Any]],
    thresholds: Sequence[float],
) -> List[Dict[str, Any]]:
    stems = sorted({row["source_stem"] for row in target_rows} | {row["source_stem"] for row in need_rows})
    metric_rows: List[Dict[str, Any]] = []
    for stem in stems:
        group_targets = [row for row in target_rows if row["source_stem"] == stem]
        group_needs = [row for row in need_rows if row["source_stem"] == stem]
        first = group_targets[0] if group_targets else group_needs[0]
        metric_rows.extend(
            compute_metric_rows(
                source_stem=stem,
                source_file=first.get("source_file", ""),
                instance_id="",
                target_rows=group_targets,
                need_rows=group_needs,
                thresholds=thresholds,
            )
        )

    metric_rows.extend(
        compute_metric_rows(
            source_stem="__OVERALL__",
            source_file="ALL",
            instance_id="",
            target_rows=target_rows,
            need_rows=need_rows,
            thresholds=thresholds,
        )
    )
    return metric_rows


def split_filter_rows(
    rows: Sequence[Dict[str, Any]],
    *,
    source_stem: str,
    split_groups: Sequence[str],
) -> List[Dict[str, Any]]:
    split_group_set = set(split_groups)
    return [
        row
        for row in rows
        if (source_stem == "__OVERALL__" or row.get("source_stem") == source_stem)
        and row.get("split_group") in split_group_set
    ]


def unique_instance_count(rows: Sequence[Dict[str, Any]]) -> int:
    return len({canonical_id(row.get("instance_id")) for row in rows if canonical_id(row.get("instance_id"))})


def split_metric_rows(
    *,
    target_rows: Sequence[Dict[str, Any]],
    need_rows: Sequence[Dict[str, Any]],
    thresholds: Sequence[float],
) -> List[Dict[str, Any]]:
    if not target_rows and not need_rows:
        return []

    source_stems = sorted(
        {row["source_stem"] for row in target_rows}
        | {row["source_stem"] for row in need_rows}
    )
    source_stems.append("__OVERALL__")

    exclusive_groups = ["seen", "task_unseen", "user_unseen", "both", "unknown"]
    marginal_groups = [
        ("task_unseen_including_both", ["task_unseen", "both"]),
        ("user_unseen_including_both", ["user_unseen", "both"]),
    ]
    rows: List[Dict[str, Any]] = []

    for source_stem in source_stems:
        for split_scope, split_defs in (
            ("exclusive", [(group, [group]) for group in exclusive_groups]),
            ("marginal", marginal_groups),
        ):
            for split_group, backing_groups in split_defs:
                group_targets = split_filter_rows(
                    target_rows,
                    source_stem=source_stem,
                    split_groups=backing_groups,
                )
                group_needs = split_filter_rows(
                    need_rows,
                    source_stem=source_stem,
                    split_groups=backing_groups,
                )
                if not group_targets and not group_needs:
                    continue
                first = group_targets[0] if group_targets else group_needs[0]
                source_file = "ALL" if source_stem == "__OVERALL__" else first.get("source_file", "")
                metric_rows = compute_metric_rows(
                    source_stem=source_stem,
                    source_file=source_file,
                    instance_id="",
                    target_rows=group_targets,
                    need_rows=group_needs,
                    thresholds=thresholds,
                )
                instance_count = unique_instance_count(group_targets or group_needs)
                for metric_row in metric_rows:
                    metric_row.update(
                        {
                            "split_scope": split_scope,
                            "split_group": split_group,
                            "instance_count": instance_count,
                        }
                    )
                rows.extend(metric_rows)

    return rows


def split_counts(split_by_instance: Dict[str, Dict[str, str]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for metadata in split_by_instance.values():
        group = metadata.get("split_group") or "unknown"
        counts[group] = counts.get(group, 0) + 1
    return dict(sorted(counts.items()))


def write_split_manifest(
    *,
    output_dir: Path,
    split_csv_paths: Sequence[Path],
    split_by_instance: Dict[str, Dict[str, str]],
) -> None:
    manifest = {
        "split_csvs": [str(path) for path in split_csv_paths],
        "instance_count": len(split_by_instance),
        "split_counts": split_counts(split_by_instance),
        "exclusive_groups": {
            "seen": "task is seen and user is seen",
            "task_unseen": "task is unseen and user is seen; excludes both",
            "user_unseen": "user is unseen and task is seen; excludes both",
            "both": "task is unseen and user is unseen",
        },
        "marginal_groups": {
            "task_unseen_including_both": "task_unseen plus both",
            "user_unseen_including_both": "user_unseen plus both",
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "split_manifest.json", "w", encoding="utf-8") as file:
        json.dump(manifest, file, ensure_ascii=False, indent=2)


def ensure_matplotlib_config() -> None:
    config_dir = Path(os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache"))
    config_dir.mkdir(parents=True, exist_ok=True)
    cache_home = Path(os.environ.setdefault("XDG_CACHE_HOME", "/tmp/fontconfig-cache"))
    cache_home.mkdir(parents=True, exist_ok=True)


def short_label(label: str, max_len: int = 38) -> str:
    if len(label) <= max_len:
        return label
    return label[: max_len - 3] + "..."


def plot_scatter(
    *,
    rows: Sequence[Dict[str, Any]],
    output_path: Path,
    thresholds: Sequence[float],
    primary_threshold: float,
    ylabel: str,
    title: str,
    dpi: int,
) -> None:
    ensure_matplotlib_config()
    matplotlib = import_required("matplotlib", "conda install -n iprag310 matplotlib")
    matplotlib.use("Agg")
    pyplot = importlib.import_module("matplotlib.pyplot")

    sorted_rows = sorted(
        rows,
        key=lambda row: (
            str(row.get("source_stem", "")),
            int(row.get("line_number") or 0),
            str(row.get("instance_id", "")),
            int(row.get("target_index") or row.get("need_index") or 0),
        ),
    )
    x_values = list(range(1, len(sorted_rows) + 1))
    y_values = [score_for_mean(row) for row in sorted_rows]
    colors = [
        "#2c7fb8" if score_for_threshold(row) >= primary_threshold else "#d95f0e"
        for row in sorted_rows
    ]

    width = min(24.0, max(12.0, len(sorted_rows) / 130.0))
    fig, axis = pyplot.subplots(figsize=(width, 6.5))
    axis.scatter(x_values, y_values, c=colors, s=12, alpha=0.72, linewidths=0)

    for threshold in thresholds:
        axis.axhline(threshold, color="#555555", linewidth=0.8, linestyle="--", alpha=0.45)
        axis.text(
            1,
            threshold + 0.004,
            f"{threshold:.2f}",
            color="#444444",
            fontsize=8,
            va="bottom",
        )

    group_ranges: List[Tuple[str, int, int]] = []
    start = 1
    previous = None
    for index, row in enumerate(sorted_rows, start=1):
        stem = str(row.get("source_stem", ""))
        if previous is None:
            previous = stem
        elif stem != previous:
            group_ranges.append((previous, start, index - 1))
            axis.axvline(index - 0.5, color="#999999", linewidth=0.8, alpha=0.35)
            start = index
            previous = stem
    if previous is not None:
        group_ranges.append((previous, start, len(sorted_rows)))

    axis.set_xticks([(left + right) / 2 for _, left, right in group_ranges])
    axis.set_xticklabels(
        [short_label(stem) for stem, _, _ in group_ranges],
        rotation=25,
        ha="right",
        fontsize=8,
    )
    axis.set_xlim(0, len(sorted_rows) + 1)
    axis.set_ylim(0, 1.02)
    axis.set_ylabel(ylabel)
    axis.set_xlabel("Ordered item index, grouped by source result file")
    axis.set_title(title)
    axis.grid(axis="y", color="#dddddd", linewidth=0.6, alpha=0.7)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)

    covered_proxy = pyplot.Line2D(
        [0],
        [0],
        marker="o",
        color="w",
        label=f">= primary threshold {primary_threshold:.2f}",
        markerfacecolor="#2c7fb8",
        markersize=6,
    )
    uncovered_proxy = pyplot.Line2D(
        [0],
        [0],
        marker="o",
        color="w",
        label=f"< primary threshold {primary_threshold:.2f}",
        markerfacecolor="#d95f0e",
        markersize=6,
    )
    axis.legend(handles=[covered_proxy, uncovered_proxy], loc="lower right", frameon=False)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    pyplot.close(fig)


def main() -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    args = parse_args()
    needs_dir = Path(args.needs_dir)
    targets_dir = Path(args.targets_dir)
    output_dir = Path(args.output_dir) if args.output_dir else needs_dir / DEFAULT_OUTPUT_SUBDIR
    thresholds = sorted(dict.fromkeys(float(value) for value in args.thresholds))
    split_csv_paths = [Path(value) for value in args.split_csv]
    split_by_instance = load_split_metadata(split_csv_paths) if split_csv_paths else {}

    targets_by_instance = load_valid_targets(targets_dir, args.text_format)
    need_files = select_need_files(needs_dir, args.max_files)
    embedder = Embedder(args.model_path, args.batch_size, args.device)

    all_target_rows: List[Dict[str, Any]] = []
    all_need_rows: List[Dict[str, Any]] = []
    instance_metric_rows: List[Dict[str, Any]] = []
    skipped_rows: List[Dict[str, Any]] = []
    jobs: List[Dict[str, Any]] = []
    texts_to_encode: List[str] = []

    for source_path in need_files:
        processed_rows = 0
        for line_number, row in iter_jsonl(source_path):
            if args.max_instances >= 0 and processed_rows >= args.max_instances:
                break
            processed_rows += 1
            instance_id = canonical_id(row.get("instance_id"))
            row_split_metadata = split_metadata_for_row(row, split_by_instance)
            if not instance_id:
                skipped_rows.append(
                    {
                        "source_stem": source_path.stem,
                        "source_file": str(source_path),
                        "line_number": line_number,
                        "instance_id": "",
                        **row_split_metadata,
                        "reason": "missing_instance_id",
                    }
                )
                continue

            targets = targets_by_instance.get(instance_id)
            if targets is None:
                skipped_rows.append(
                    {
                        "source_stem": source_path.stem,
                        "source_file": str(source_path),
                        "line_number": line_number,
                        "instance_id": instance_id,
                        **row_split_metadata,
                        "reason": "missing_target_json",
                    }
                )
                continue
            if not targets:
                skipped_rows.append(
                    {
                        "source_stem": source_path.stem,
                        "source_file": str(source_path),
                        "line_number": line_number,
                        "instance_id": instance_id,
                        **row_split_metadata,
                        "reason": "no_valid_targets",
                    }
                )
                continue

            raw_needs = row.get("user_needs")
            if not isinstance(raw_needs, list):
                raise ValueError(f"{source_path}:{line_number} is missing list field user_needs.")
            needs = [need for need in raw_needs if isinstance(need, dict)]
            texts_to_encode.extend(clean_text(target.get("_target_text")) for target in targets)
            texts_to_encode.extend(need_text(need, args.text_format) for need in needs)
            jobs.append(
                {
                    "source_path": source_path,
                    "line_number": line_number,
                    "row": row,
                    "targets": targets,
                }
            )

    if texts_to_encode:
        unique_text_count = len(dict.fromkeys(texts_to_encode))
        print(f"Encoding {unique_text_count} unique target/need texts...", flush=True)
        embedder.encode(texts_to_encode)

    for job in jobs:
        source_path = job["source_path"]
        row_split_metadata = split_metadata_for_row(job["row"], split_by_instance)
        target_rows, need_rows = evaluate_instance(
            embedder=embedder,
            source_path=source_path,
            line_number=job["line_number"],
            row=job["row"],
            targets=job["targets"],
            text_format=args.text_format,
            primary_threshold=args.primary_threshold,
        )
        for row in target_rows:
            row.update(row_split_metadata)
        for row in need_rows:
            row.update(row_split_metadata)
        all_target_rows.extend(target_rows)
        all_need_rows.extend(need_rows)
        metric_rows = compute_metric_rows(
            source_stem=source_path.stem,
            source_file=str(source_path),
            instance_id=canonical_id(job["row"].get("instance_id")),
            target_rows=target_rows,
            need_rows=need_rows,
            thresholds=thresholds,
        )
        for row in metric_rows:
            row.update(row_split_metadata)
        instance_metric_rows.extend(metric_rows)

    file_rows = file_metric_rows(
        target_rows=all_target_rows,
        need_rows=all_need_rows,
        thresholds=thresholds,
    )

    write_csv(output_dir / "metrics_by_file.csv", file_rows, METRIC_FIELDS)
    write_csv(output_dir / "metrics_by_instance.csv", instance_metric_rows, METRIC_FIELDS)
    write_csv(output_dir / "target_matches.csv", all_target_rows, TARGET_MATCH_FIELDS)
    write_csv(output_dir / "need_matches.csv", all_need_rows, NEED_MATCH_FIELDS)
    write_csv(output_dir / "skipped_instances.csv", skipped_rows, SKIPPED_FIELDS)
    if split_by_instance:
        write_csv(
            output_dir / "metrics_by_split.csv",
            split_metric_rows(
                target_rows=all_target_rows,
                need_rows=all_need_rows,
                thresholds=thresholds,
            ),
            SPLIT_METRIC_FIELDS,
        )
        write_split_manifest(
            output_dir=output_dir,
            split_csv_paths=split_csv_paths,
            split_by_instance=split_by_instance,
        )

    if not args.skip_plots:
        plot_scatter(
            rows=all_target_rows,
            output_path=output_dir / "target_max_similarity_scatter.png",
            thresholds=thresholds,
            primary_threshold=args.primary_threshold,
            ylabel="Target max cosine similarity",
            title="Max similarity from each valid elicitation target to user needs",
            dpi=args.dpi,
        )
        plot_scatter(
            rows=all_need_rows,
            output_path=output_dir / "need_max_similarity_scatter.png",
            thresholds=thresholds,
            primary_threshold=args.primary_threshold,
            ylabel="Need max cosine similarity",
            title="Max similarity from each user need to valid elicitation targets",
            dpi=args.dpi,
        )

    print(f"Wrote evaluation outputs to {output_dir}")
    print(f"Needs files evaluated: {len(need_files)}")
    print(f"Target match rows: {len(all_target_rows)}")
    print(f"Need match rows: {len(all_need_rows)}")
    print(f"Skipped rows: {len(skipped_rows)}")
    if split_by_instance:
        print(f"Split metadata rows: {len(split_by_instance)}")


if __name__ == "__main__":
    main()
