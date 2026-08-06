#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any


def package_root() -> Path:
    env_root = os.environ.get("GSTEER_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path(__file__).resolve().parents[1]


def canonical_id(value: Any) -> str:
    return "" if value is None else str(value).strip()


def validation_output_root() -> Path:
    env_path = os.environ.get("GSTEER_VALIDATION_OUTPUT_DIR")
    if env_path:
        return Path(env_path).expanduser().resolve()
    return Path(tempfile.gettempdir()) / "gsteer_validation_outputs"


def main() -> None:
    root = package_root()
    parser = argparse.ArgumentParser(
        description="Replay cached G-STEER rollout rows as a local mock inference path."
    )
    parser.add_argument(
        "--input-jsonl",
        type=Path,
        default=root / "examples/inference/gsteer_cached_rollout.jsonl",
    )
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        default=validation_output_root() / "mock_inference/gsteer_cached_rollout.jsonl",
    )
    parser.add_argument("--instance-id", action="append", default=[])
    args = parser.parse_args()

    requested = {canonical_id(value) for value in args.instance_id if canonical_id(value)}
    rows = []
    with args.input_jsonl.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            row = json.loads(line)
            if requested and canonical_id(row.get("instance_id")) not in requested:
                continue
            rows.append(row)

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.output_jsonl.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"wrote cached inference rows={len(rows)} to {args.output_jsonl}")


if __name__ == "__main__":
    main()
