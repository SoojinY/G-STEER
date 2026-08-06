#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any, Iterable


def package_root() -> Path:
    env_root = os.environ.get("GSTEER_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path(__file__).resolve().parents[1]


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            yield row


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def validate_split_manifest(root: Path) -> None:
    split_path = root / "splits/test_split_id_balanced.csv"
    require(split_path.exists(), f"Missing combined test split manifest: {split_path}")
    with split_path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
    require(reader.fieldnames is not None, f"{split_path} missing header")
    instance_ids = [str(row.get("instance id", "")).strip() for row in rows]
    require(len(instance_ids) == 45, f"{split_path} should contain 45 instance IDs")
    require(len(instance_ids) == len(set(instance_ids)), f"{split_path} contains duplicate instance IDs")

    obsolete_default = 'BALANCED_DIR / "test_split_id_balanced.csv"'
    expected_default = 'PROJECT_ROOT / "splits/test_split_id_balanced.csv"'
    for relative_path in [
        "codes/train_agent_sft.py",
        "codes/train_agent_grpo.py",
        "codes/inference.py",
    ]:
        text = (root / relative_path).read_text(encoding="utf-8")
        require(obsolete_default not in text, f"{relative_path} still uses the obsolete balanced/ split default")
        require(expected_default in text, f"{relative_path} does not use the splits/ test default")


def validate_model_artifact(root: Path) -> None:
    model_dir = root / "models/gsteer-qwen3-8b-lora-slot-sft-grpo"
    config_path = model_dir / "adapter_config.json"
    weight_path = model_dir / "adapter_model.safetensors"
    require(config_path.exists(), f"Missing released adapter config: {config_path}")
    require(weight_path.exists(), f"Missing released adapter weight: {weight_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    require(config.get("base_model_name_or_path") == "Qwen/Qwen3-8B", "Unexpected adapter base model")
    require(config.get("peft_type") == "LORA", "Released adapter is not marked as LoRA")
    require(weight_path.stat().st_size > 1_000_000, "Adapter weight looks too small to be a real checkpoint file")
    with weight_path.open("rb") as file:
        prefix = file.read(128)
    require(
        not prefix.startswith(b"version https://git-lfs.github.com/spec/v1"),
        "Adapter weight is an unresolved Git LFS pointer",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate bundled anonymized example schemas.")
    parser.add_argument("--root", type=Path, default=package_root())
    args = parser.parse_args()
    root = args.root.resolve()
    validate_split_manifest(root)
    validate_model_artifact(root)

    target_dir = root / "examples/coverage/targets"
    target_files = sorted(target_dir.glob("*.json"))
    require(bool(target_files), f"No target JSON files found in {target_dir}")
    for path in target_files:
        data = json.loads(path.read_text(encoding="utf-8"))
        require(isinstance(data.get("elicitation_targets"), list), f"{path} missing elicitation_targets")
        require(data.get("instance_id") is not None, f"{path} missing instance_id")

    needs_path = root / "examples/coverage/user_needs/gsteer_sample_user_needs.jsonl"
    need_rows = list(read_jsonl(needs_path))
    require(bool(need_rows), f"No user-need rows found in {needs_path}")
    for row in need_rows:
        require(row.get("instance_id") is not None, "user-need row missing instance_id")
        require(isinstance(row.get("user_needs"), list), "user-need row missing user_needs list")

    for csv_path in [
        root / "examples/coverage/cached_matches/target_matches.csv",
        root / "examples/coverage/cached_matches/need_matches.csv",
        root / "examples/coverage/expected_metrics/metrics_by_instance.csv",
    ]:
        with csv_path.open("r", encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            rows = list(reader)
        require(reader.fieldnames is not None, f"{csv_path} missing header")
        require(bool(rows), f"{csv_path} has no rows")

    print(f"validated target_files={len(target_files)} user_need_rows={len(need_rows)}")


if __name__ == "__main__":
    main()
