#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


def package_root() -> Path:
    env_root = os.environ.get("GSTEER_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path(__file__).resolve().parents[1]


ROOT = package_root()
sys.path.insert(0, str(ROOT / "codes"))

from evaluate_elicitation_target_coverage import (  # noqa: E402
    METRIC_FIELDS,
    NEED_MATCH_FIELDS,
    TARGET_MATCH_FIELDS,
    compute_metric_rows,
    file_metric_rows,
    write_csv,
)


NUMERIC_INPUT_FIELDS = {"max_similarity", "effective_weight"}


def validation_output_root() -> Path:
    env_path = os.environ.get("GSTEER_VALIDATION_OUTPUT_DIR")
    if env_path:
        return Path(env_path).expanduser().resolve()
    return Path(tempfile.gettempdir()) / "gsteer_validation_outputs"


def parse_value(key: str, value: str) -> Any:
    text = value.strip()
    if text == "":
        return ""
    if key not in NUMERIC_INPUT_FIELDS:
        return value
    lowered = text.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    try:
        number = float(text)
    except ValueError:
        return value
    if math.isfinite(number):
        return number
    return value


def read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as file:
        return [
            {key: parse_value(key, value or "") for key, value in row.items()}
            for row in csv.DictReader(file)
        ]


def id_sort_key(value: Any) -> tuple[int, Any]:
    text = str(value)
    if text.isdigit():
        return (0, int(text))
    return (1, text)


def compare_csv(actual_path: Path, expected_path: Path, *, tolerance: float) -> None:
    with actual_path.open("r", encoding="utf-8", newline="") as file:
        actual_rows = list(csv.DictReader(file))
    with expected_path.open("r", encoding="utf-8", newline="") as file:
        expected_rows = list(csv.DictReader(file))
    if len(actual_rows) != len(expected_rows):
        raise AssertionError(f"row count mismatch: {actual_path} vs {expected_path}")
    for index, (actual, expected) in enumerate(zip(actual_rows, expected_rows), start=1):
        if actual.keys() != expected.keys():
            raise AssertionError(f"header mismatch at row {index}")
        for key in actual:
            left = actual[key]
            right = expected[key]
            try:
                left_float = float(left)
                right_float = float(right)
            except ValueError:
                if left != right:
                    raise AssertionError(f"row {index} field {key}: {left!r} != {right!r}")
            else:
                if abs(left_float - right_float) > tolerance:
                    raise AssertionError(f"row {index} field {key}: {left_float} != {right_float}")


def write_threshold_summary(path: Path, rows: Iterable[dict[str, Any]], threshold: float) -> None:
    summary_rows = []
    for row in rows:
        if row.get("source_stem") != "__OVERALL__":
            continue
        if abs(float(row.get("threshold")) - threshold) > 1e-9:
            continue
        copied = dict(row)
        copied["WCov"] = copied.get("weighted_coverage", "")
        copied["E-WCov"] = copied.get("soft_weighted_target_coverage", "")
        summary_rows.append(copied)
    fields = list(METRIC_FIELDS) + ["WCov", "E-WCov"]
    write_csv(path, summary_rows, fields)


def main() -> None:
    root = package_root()
    parser = argparse.ArgumentParser(
        description="Evaluate cached coverage match rows with the G-STEER metric functions."
    )
    parser.add_argument(
        "--target-matches",
        type=Path,
        default=root / "examples/coverage/cached_matches/target_matches.csv",
    )
    parser.add_argument(
        "--need-matches",
        type=Path,
        default=root / "examples/coverage/cached_matches/need_matches.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=validation_output_root() / "cached_coverage_eval",
    )
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.45, 0.50, 0.55, 0.60, 0.65, 0.70])
    parser.add_argument("--primary-threshold", type=float, default=0.55)
    parser.add_argument(
        "--expected-instance-metrics",
        type=Path,
        default=root / "examples/coverage/expected_metrics/metrics_by_instance.csv",
    )
    parser.add_argument(
        "--expected-file-metrics",
        type=Path,
        default=root / "examples/coverage/expected_metrics/metrics_by_file.csv",
    )
    parser.add_argument("--tolerance", type=float, default=1e-6)
    args = parser.parse_args()

    target_rows = read_csv(args.target_matches)
    need_rows = read_csv(args.need_matches)
    instance_ids = sorted(
        {str(row.get("instance_id")) for row in target_rows + need_rows},
        key=id_sort_key,
    )

    instance_metrics = []
    for instance_id in instance_ids:
        grouped_targets = [row for row in target_rows if str(row.get("instance_id")) == instance_id]
        grouped_needs = [row for row in need_rows if str(row.get("instance_id")) == instance_id]
        first = (grouped_targets or grouped_needs)[0]
        instance_metrics.extend(
            compute_metric_rows(
                source_stem=str(first.get("source_stem", "")),
                source_file=str(first.get("source_file", "")),
                instance_id=instance_id,
                target_rows=grouped_targets,
                need_rows=grouped_needs,
                thresholds=args.thresholds,
            )
        )

    file_metrics = file_metric_rows(
        target_rows=target_rows,
        need_rows=need_rows,
        thresholds=args.thresholds,
    )
    for row in file_metrics:
        if row.get("source_file") != "ALL":
            row["source_file"] = "examples/coverage/user_needs/gsteer_sample_user_needs.jsonl"

    write_csv(args.output_dir / "metrics_by_instance.csv", instance_metrics, METRIC_FIELDS)
    write_csv(args.output_dir / "metrics_by_file.csv", file_metrics, METRIC_FIELDS)
    write_threshold_summary(args.output_dir / "threshold_0.55_summary.csv", file_metrics, args.primary_threshold)

    if args.expected_instance_metrics.exists():
        compare_csv(
            args.output_dir / "metrics_by_instance.csv",
            args.expected_instance_metrics,
            tolerance=args.tolerance,
        )
        print(f"matched expected instance metrics: {args.expected_instance_metrics}")
    if args.expected_file_metrics.exists():
        compare_csv(
            args.output_dir / "metrics_by_file.csv",
            args.expected_file_metrics,
            tolerance=args.tolerance,
        )
        print(f"matched expected file metrics: {args.expected_file_metrics}")

    print(f"target_rows={len(target_rows)} need_rows={len(need_rows)} instance_metrics={len(instance_metrics)}")
    print(f"wrote outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
