#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import os
import random
import re
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from jinja2 import Template


def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as file:
        return file.read()


def read_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as file:
        obj = json.load(file)
    if not isinstance(obj, dict):
        raise ValueError(f"Input file must contain a JSON object: {path}")
    return obj


def canonical_id(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def requested_values(csv_text: str = "", repeated_values: Sequence[Any] = ()) -> set[str]:
    requested = {canonical_id(value) for value in repeated_values if canonical_id(value)}
    for value in str(csv_text).split(","):
        value = canonical_id(value)
        if value:
            requested.add(value)
    return requested


def value_sort_key(value: Any) -> Tuple[int, Any]:
    text = str(value)
    if text.isdigit():
        return (0, int(text))
    return (1, text)


def user_sort_key(user_id: str) -> Tuple[int, Any]:
    match = re.fullmatch(r"User(\d+)", str(user_id))
    if match:
        return (0, int(match.group(1)))
    return (1, str(user_id))


def safe_filename(value: Any, fallback: str = "unknown") -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", canonical_id(value))
    return safe or fallback


def safe_user_filename(user_id: Any) -> str:
    return safe_filename(user_id, fallback="unknown_user")


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(obj, file, ensure_ascii=False, indent=2)


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> Iterable[Tuple[int, Dict[str, Any]]]:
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


def read_jsonl_rows(path: Path) -> List[Dict[str, Any]]:
    return [row for _, row in read_jsonl(path)]


def atomic_temp_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")


def write_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = atomic_temp_path(path)
    try:
        with open(temp_path, "w", encoding="utf-8") as file:
            json.dump(obj, file, ensure_ascii=False, indent=2)
            file.write("\n")
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def write_jsonl_atomic(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = atomic_temp_path(path)
    try:
        with open(temp_path, "w", encoding="utf-8") as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def clip(text: str, n: int = 500) -> str:
    return text if len(text) <= n else text[:n] + " ..."


def input_sort_key(path: Path) -> Any:
    return value_sort_key(path.stem)


def list_input_paths(input_dir: Path) -> List[Path]:
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    paths = [
        path
        for path in input_dir.glob("*.json")
        if path.is_file() and not path.name.startswith("_")
    ]
    return sorted(paths, key=input_sort_key)


def select_paths(
    paths: List[Path],
    sample_k: int,
    *,
    shuffle: bool,
    seed: int,
) -> List[Path]:
    selected = list(paths)
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(selected)
    if sample_k < 0:
        return selected
    return selected[:sample_k]


def render_prompt(
    template_text: str,
    *,
    task_query: str,
    elicitation_targets: List[Dict[str, Any]],
) -> str:
    template = Template(template_text)
    return template.render(
        task_query=task_query,
        elicitation_targets_json=json.dumps(
            elicitation_targets,
            ensure_ascii=False,
            indent=2,
        ),
    )


def try_parse_json_array(text: str) -> Optional[List[Any]]:
    text = text.strip()
    if not text:
        return None

    for candidate in json_candidates(text):
        for repaired_candidate in syntax_candidate_variants(candidate):
            try:
                parsed = json.loads(repaired_candidate)
            except Exception:
                continue
            if isinstance(parsed, list):
                return parsed
    return None


def json_candidates(text: str) -> Iterable[str]:
    yield text

    fenced_matches = re.findall(
        r"```(?:json)?\s*(.*?)```",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    for fenced in fenced_matches:
        yield fenced.strip()

    first_array = text.find("[")
    last_array = text.rfind("]")
    if first_array != -1 and last_array != -1 and last_array > first_array:
        yield text[first_array : last_array + 1]


def syntax_candidate_variants(candidate: str) -> Iterable[str]:
    yield candidate

    without_trailing_commas = re.sub(r",\s*([}\]])", r"\1", candidate)
    if without_trailing_commas != candidate:
        yield without_trailing_commas

    without_duplicate_commas = re.sub(r",\s*,+", ",", without_trailing_commas)
    if without_duplicate_commas not in {candidate, without_trailing_commas}:
        yield without_duplicate_commas
