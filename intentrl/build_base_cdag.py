#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from jinja2 import Template


SYSTEM_PROMPT = (
    "You are a careful clarification-graph generation assistant. "
    "Return ONLY one valid JSON object that matches the requested schema."
)
JSONISH_TRANSLATION = str.maketrans(
    {
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
        "：": ":",
        "，": ",",
        "\ufeff": "",
        "\u200b": "",
        "\u200c": "",
        "\u200d": "",
    }
)
NODE_ID_PATTERN = re.compile(r"q([1-9]\d*)$")


def read_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def write_json(path: str, obj: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(obj, file, ensure_ascii=False, indent=2)


def safe_read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as file:
        return file.read()


def clip(text: str, n: int = 400) -> str:
    return text if len(text) <= n else text[:n] + " ..."


def resolve_local_hf_snapshot(model_name_or_path: str) -> Optional[str]:
    if os.path.isdir(model_name_or_path):
        return model_name_or_path

    if "/" not in model_name_or_path:
        return None

    owner, model_name = model_name_or_path.split("/", 1)
    cache_root = Path.home() / ".cache" / "huggingface" / "hub"
    model_dir = cache_root / f"models--{owner}--{model_name}"
    snapshots_dir = model_dir / "snapshots"
    if not snapshots_dir.exists():
        return None

    snapshots = sorted(path for path in snapshots_dir.iterdir() if path.is_dir())
    if not snapshots:
        return None
    return str(snapshots[-1])


def try_parse_json(text: str) -> Optional[Any]:
    text = text.translate(JSONISH_TRANSLATION).strip()
    if not text:
        return None

    decoder = json.JSONDecoder()
    candidates: List[str] = []

    def add_candidate(candidate: str) -> None:
        candidate = candidate.translate(JSONISH_TRANSLATION).strip()
        if candidate and candidate not in candidates:
            candidates.append(candidate)

    add_candidate(text)
    add_candidate(re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE))

    for fenced_match in re.finditer(
        r"```(?:json)?\s*(.*?)```",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    ):
        add_candidate(fenced_match.group(1))

    for candidate in candidates:
        try:
            return json.loads(candidate)
        except Exception:
            pass

        for match in re.finditer(r"[\{\[]", candidate):
            snippet = candidate[match.start() :]
            try:
                parsed, _ = decoder.raw_decode(snippet)
                return parsed
            except Exception:
                continue

    return None


class QwenBackend:
    def __init__(
        self,
        model_name_or_path: str,
        max_new_tokens: int = 1024,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "QwenBackend requires both torch and transformers to be installed "
                "in the current Python environment."
            ) from exc

        self.torch = torch
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p

        resolved_model_path = resolve_local_hf_snapshot(model_name_or_path) or model_name_or_path
        local_files_only = os.path.isdir(resolved_model_path)

        self.tokenizer = AutoTokenizer.from_pretrained(
            resolved_model_path,
            local_files_only=local_files_only,
            trust_remote_code=True,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            resolved_model_path,
            torch_dtype="auto",
            device_map="auto",
            local_files_only=local_files_only,
            trust_remote_code=True,
        )

        generation_config = self.model.generation_config
        generation_config.do_sample = self.temperature > 0
        if self.temperature > 0:
            generation_config.temperature = self.temperature
            generation_config.top_p = self.top_p
        else:
            generation_config.temperature = None
            generation_config.top_p = None
            generation_config.top_k = None

    def generate(self, user_prompt: str, system_prompt: Optional[str] = None) -> str:
        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})

        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(prompt_text, return_tensors="pt")
        inputs = {key: value.to(self.model.device) for key, value in inputs.items()}

        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.temperature > 0,
            "pad_token_id": self.tokenizer.eos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if self.temperature > 0:
            gen_kwargs["temperature"] = self.temperature
            gen_kwargs["top_p"] = self.top_p

        with self.torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)

        input_length = inputs["input_ids"].shape[-1]
        generated_ids = outputs[0][input_length:]
        return self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser(
        description="Generate base C-DAG JSON files from simple_task inputs."
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=str(script_dir / "cdag" / "simple_task"),
        help="Directory containing {task_id}.json simple_task files.",
    )
    parser.add_argument(
        "--task-id",
        type=str,
        default=None,
        help="If provided, only process this task id.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=-1,
        help="If positive, only process the first N simple_task files.",
    )
    parser.add_argument(
        "--prompt-path",
        type=str,
        default=str(script_dir / "prompts" / "3_base_graph_construction.jinja2"),
        help="Prompt template path for base graph construction.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(script_dir / "cdag" / "base_cdag"),
        help="Directory where {task_id}.json files will be written.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="Qwen/Qwen2.5-32B-Instruct",
        help="HF model name or local path.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    return parser.parse_args()


def render_prompt(template_text: str, task: str, missing_intent: List[str]) -> str:
    template = Template(template_text)
    return template.render(
        task=task,
        intent_list_str=json.dumps(missing_intent, ensure_ascii=False, indent=2),
    )


def normalize_missing_intent(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []

    normalized: List[str] = []
    for item in value:
        if item is None:
            continue
        item_text = str(item).strip()
        if item_text:
            normalized.append(item_text)
    return normalized


def resolve_input_paths(input_dir: str, task_id: Optional[str]) -> List[Path]:
    input_path = Path(input_dir)
    if task_id is not None:
        task_path = input_path / f"{task_id}.json"
        if not task_path.exists():
            raise FileNotFoundError(f"simple_task file not found: {task_path}")
        return [task_path]

    if not input_path.exists():
        raise FileNotFoundError(f"Input directory not found: {input_path}")

    def sort_key(path: Path) -> Tuple[int, Any]:
        stem = path.stem
        return (0, int(stem)) if stem.isdigit() else (1, stem)

    paths = sorted(input_path.glob("*.json"), key=sort_key)
    if not paths:
        raise FileNotFoundError(f"No JSON files found in input directory: {input_path}")
    return paths


def resolve_task_id(row: Dict[str, Any], path: Path) -> str:
    value = row.get("task_id")
    if value is None:
        value = row.get("taskid")
    if value is None:
        value = path.stem
    return str(value)


def resolve_simple_query(row: Dict[str, Any], task_id: str) -> str:
    simple_query = row.get("simple_query")
    if isinstance(simple_query, str) and simple_query.strip():
        return simple_query.strip()

    task = row.get("task")
    if isinstance(task, str) and task.strip():
        return task.strip()

    raise ValueError(
        f"Task {task_id} is missing both a non-empty 'simple_query' and fallback 'task'."
    )


def parse_model_output(raw_text: str) -> Dict[str, Any]:
    parsed = try_parse_json(raw_text)
    if not isinstance(parsed, dict):
        raise ValueError(
            "Model output is not a valid JSON object. "
            f"Raw output snippet: {clip(raw_text.strip() or '<empty>')}"
        )
    return parsed


def _collect_node_ids(nodes: List[Dict[str, Any]]) -> List[str]:
    node_ids: List[str] = []
    seen: Set[str] = set()

    for expected_index, node in enumerate(nodes, start=1):
        node_id = node.get("id")
        if not isinstance(node_id, str) or not node_id.strip():
            raise ValueError("Each node must have a non-empty string id.")
        if node_id in seen:
            raise ValueError(f"Duplicate node id detected: {node_id}")

        match = NODE_ID_PATTERN.fullmatch(node_id)
        if match is None:
            raise ValueError(f"Invalid node id format: {node_id}")
        if int(match.group(1)) != expected_index:
            raise ValueError(
                f"Node ids must be sequential in ascending order; expected q{expected_index}, got {node_id}."
            )

        seen.add(node_id)
        node_ids.append(node_id)

    return node_ids


def _build_adjacency(
    nodes: List[Dict[str, Any]],
    node_ids: List[str],
) -> Tuple[Dict[str, List[str]], Dict[str, int]]:
    node_id_set = set(node_ids)
    adjacency: Dict[str, List[str]] = {node_id: [] for node_id in node_ids}
    indegree: Dict[str, int] = {node_id: 0 for node_id in node_ids}

    for node in nodes:
        node_id = node["id"]
        text = node.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Node {node_id} must have non-empty text.")

        options = node.get("options")
        if not isinstance(options, list):
            raise ValueError(f"Node {node_id} must contain an options list.")
        if len(options) not in (2, 3):
            raise ValueError(
                f"Node {node_id} must have exactly 2 or 3 options, got {len(options)}."
            )

        for option in options:
            if not isinstance(option, dict):
                raise ValueError(f"Each option in node {node_id} must be an object.")

            option_text = option.get("text")
            if not isinstance(option_text, str) or not option_text.strip():
                raise ValueError(f"Each option in node {node_id} must have non-empty text.")

            next_node_id = option.get("next_node_id")
            if next_node_id is None:
                continue
            if not isinstance(next_node_id, str) or not next_node_id.strip():
                raise ValueError(
                    f"Node {node_id} has an invalid next_node_id: {next_node_id!r}"
                )
            if next_node_id not in node_id_set:
                raise ValueError(
                    f"Node {node_id} points to unknown next_node_id: {next_node_id}"
                )

            adjacency[node_id].append(next_node_id)
            indegree[next_node_id] += 1

    return adjacency, indegree


def _ensure_acyclic(adjacency: Dict[str, List[str]]) -> None:
    visited: Set[str] = set()
    visiting: Set[str] = set()

    def dfs(node_id: str) -> None:
        if node_id in visiting:
            raise ValueError(f"Graph contains a cycle involving node: {node_id}")
        if node_id in visited:
            return

        visiting.add(node_id)
        for next_node_id in adjacency[node_id]:
            dfs(next_node_id)
        visiting.remove(node_id)
        visited.add(node_id)

    for node_id in adjacency:
        if node_id not in visited:
            dfs(node_id)


def validate_cdag(cdag: Dict[str, Any]) -> None:
    required_keys = {"start_node_ids", "nodes"}
    missing_keys = [key for key in required_keys if key not in cdag]
    if missing_keys:
        raise ValueError(f"Missing required C-DAG keys: {missing_keys}")

    start_node_ids = cdag.get("start_node_ids")
    nodes = cdag.get("nodes")
    if not isinstance(start_node_ids, list):
        raise ValueError("start_node_ids must be a list.")
    if not isinstance(nodes, list):
        raise ValueError("nodes must be a list.")

    if not nodes:
        if start_node_ids:
            raise ValueError("Empty graphs must use an empty start_node_ids list.")
        return

    node_ids = _collect_node_ids(nodes)
    node_id_set = set(node_ids)

    normalized_start_node_ids: List[str] = []
    seen_start_node_ids: Set[str] = set()
    for start_node_id in start_node_ids:
        if not isinstance(start_node_id, str) or start_node_id not in node_id_set:
            raise ValueError(f"Invalid start_node_id: {start_node_id!r}")
        if start_node_id in seen_start_node_ids:
            raise ValueError(f"Duplicate start_node_id detected: {start_node_id}")
        seen_start_node_ids.add(start_node_id)
        normalized_start_node_ids.append(start_node_id)

    adjacency, indegree = _build_adjacency(nodes, node_ids)
    _ensure_acyclic(adjacency)

    expected_start_node_ids = [node_id for node_id in node_ids if indegree[node_id] == 0]
    if normalized_start_node_ids != expected_start_node_ids:
        raise ValueError(
            "start_node_ids must exactly match nodes with no incoming edges. "
            f"Expected {expected_start_node_ids}, got {normalized_start_node_ids}."
        )


def build_base_cdag(
    backend: QwenBackend,
    template_text: str,
    simple_query: str,
    missing_intent: List[str],
) -> Dict[str, Any]:
    prompt = render_prompt(template_text, simple_query, missing_intent)
    raw_output = backend.generate(prompt, system_prompt=SYSTEM_PROMPT)
    parsed = parse_model_output(raw_output)
    validate_cdag(parsed)
    return parsed


def main() -> None:
    args = parse_args()

    input_paths = resolve_input_paths(args.input_dir, args.task_id)
    if args.task_id is None and args.max_samples > 0:
        input_paths = input_paths[: args.max_samples]
    template_text = safe_read_text(args.prompt_path)

    backend: Optional[QwenBackend] = None

    for index, input_path in enumerate(input_paths, start=1):
        row = read_json(str(input_path))
        task_id = resolve_task_id(row, input_path)
        simple_query = resolve_simple_query(row, task_id)
        missing_intent = normalize_missing_intent(row.get("missing_intent"))

        print(f"[{index}/{len(input_paths)}] generating base_cdag for task_id={task_id}")

        if missing_intent:
            if backend is None:
                backend = QwenBackend(
                    model_name_or_path=args.model_path,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                )
            cdag = build_base_cdag(
                backend=backend,
                template_text=template_text,
                simple_query=simple_query,
                missing_intent=missing_intent,
            )
        else:
            cdag = {"start_node_ids": [], "nodes": []}

        output_payload = {
            "task_id": int(task_id) if task_id.isdigit() else task_id,
            "simple_query": simple_query,
            "missing_intent": missing_intent,
            **cdag,
        }

        output_path = os.path.join(args.output_dir, f"{task_id}.json")
        write_json(output_path, output_payload)

    print(f"Saved {len(input_paths)} base_cdag files to: {args.output_dir}")


if __name__ == "__main__":
    main()
