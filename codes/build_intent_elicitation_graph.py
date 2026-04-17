#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import random
import re
from collections import deque
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from jinja2 import Template


DEFAULT_INPUT_DIR = "/lustre/soojiny/User-DR/data/elicitation_target_valid_gpt"
DEFAULT_PROMPT = (
    "/lustre/soojiny/User-DR/prompts/2_intent_elicitation_graph_construction.jinja2"
)
DEFAULT_OUTPUT_DIR = "/lustre/soojiny/User-DR/data/intent_elicitation_graph"
DEFAULT_MODEL_PATH = "Qwen/Qwen2.5-32B-Instruct"

SYSTEM_PROMPT = (
    "You are a careful Intent Elicitation Graph construction assistant. "
    "Return ONLY one valid JSON array that matches the requested schema."
)

PROMPT_TARGET_FIELDS = [
    "target_id",
    "elicitation_target",
    "question_seed",
    "answer_seed",
    "option_hints",
    "effective_weight",
]

GRAPH_NODE_FIELDS = ["id", "is_essential", "can_activate_late", "next_node_ids"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build instance-level Intent Elicitation Graphs from validated "
            "elicitation target JSON files."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=DEFAULT_INPUT_DIR,
        help="Directory containing validated {instance_id}.json files.",
    )
    parser.add_argument("--prompt", type=str, default=DEFAULT_PROMPT, help="Jinja2 prompt.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for graph {instance_id}.json outputs and run summary.",
    )
    parser.add_argument("--model-path", type=str, default=DEFAULT_MODEL_PATH, help="HF model.")
    parser.add_argument(
        "--sample-k",
        type=int,
        default=-1,
        help="Number of files to process; use a negative value for all files.",
    )
    parser.add_argument(
        "--shuffle",
        action="store_true",
        help="Shuffle files before taking --sample-k.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for --shuffle.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate outputs that already exist.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=4096,
        help="Generation token budget.",
    )
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature.")
    parser.add_argument("--top-p", type=float, default=1.0, help="Nucleus sampling value.")
    parser.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="Maximum LLM retries after a validation failure.",
    )
    return parser.parse_args()


class QwenBackend:
    def __init__(
        self,
        model_name_or_path: str,
        max_new_tokens: int = 4096,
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

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype="auto",
            device_map="auto",
            trust_remote_code=True,
        )

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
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
            "top_p": self.top_p,
            "pad_token_id": self.tokenizer.eos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if self.temperature > 0:
            gen_kwargs["temperature"] = self.temperature

        with self.torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)

        input_len = inputs["input_ids"].shape[-1]
        gen_ids = outputs[0][input_len:]
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        obj = json.load(file)
    if not isinstance(obj, dict):
        raise ValueError(f"Input file must contain a JSON object: {path}")
    return obj


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(obj, file, ensure_ascii=False, indent=2)


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as file:
        return file.read()


def clip(text: str, n: int = 500) -> str:
    return text if len(text) <= n else text[:n] + " ..."


def input_sort_key(path: Path) -> Any:
    stem = path.stem
    if stem.isdigit():
        return (0, int(stem))
    return (1, stem)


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


def keep_targets_from_payload(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    targets = payload.get("elicitation_targets")
    if not isinstance(targets, list):
        raise ValueError("Input payload must include an elicitation_targets list.")

    prompt_targets: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()
    for index, target in enumerate(targets, start=1):
        if not isinstance(target, dict):
            raise ValueError(f"Target #{index} must be a JSON object.")

        validation = target.get("validation")
        if not isinstance(validation, dict) or validation.get("decision") != "KEEP":
            continue

        target_id = target.get("target_id")
        if not isinstance(target_id, str) or not target_id.strip():
            raise ValueError(f"KEEP target #{index} is missing target_id.")
        target_id = target_id.strip()
        if target_id in seen_ids:
            raise ValueError(f"Duplicate KEEP target_id: {target_id}")
        seen_ids.add(target_id)

        prompt_target: Dict[str, Any] = {"target_id": target_id}
        for field in PROMPT_TARGET_FIELDS[1:]:
            if field not in target:
                raise ValueError(f"KEEP target {target_id} is missing field {field!r}.")
            prompt_target[field] = target[field]

        option_hints = prompt_target["option_hints"]
        if not isinstance(option_hints, list):
            raise ValueError(f"KEEP target {target_id} option_hints must be a list.")
        prompt_target["option_hints"] = [
            str(option).strip() for option in option_hints if str(option).strip()
        ]
        prompt_targets.append(prompt_target)

    return prompt_targets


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


def normalize_graph_nodes(
    parsed_nodes: List[Any],
    *,
    expected_target_ids: List[str],
) -> List[Dict[str, Any]]:
    expected_set = set(expected_target_ids)
    node_by_id: Dict[str, Dict[str, Any]] = {}

    if len(expected_target_ids) != len(expected_set):
        raise ValueError("Input KEEP targets contain duplicate target ids.")
    if len(parsed_nodes) != len(expected_target_ids):
        raise ValueError(
            "Model output node count does not match KEEP target count: "
            f"{len(parsed_nodes)} != {len(expected_target_ids)}"
        )

    required_keys = set(GRAPH_NODE_FIELDS)
    for index, node in enumerate(parsed_nodes, start=1):
        if not isinstance(node, dict):
            raise ValueError(f"Graph node #{index} must be a JSON object.")
        node_keys = set(node.keys())
        if node_keys != required_keys:
            missing = sorted(required_keys - node_keys)
            extra = sorted(node_keys - required_keys)
            raise ValueError(
                f"Graph node #{index} must contain exactly {GRAPH_NODE_FIELDS}; "
                f"missing={missing}, extra={extra}"
            )

        node_id = node.get("id")
        if not isinstance(node_id, str) or not node_id.strip():
            raise ValueError(f"Graph node #{index} is missing a non-empty id.")
        node_id = node_id.strip()
        if node_id not in expected_set:
            raise ValueError(f"Graph node #{index} has unknown id: {node_id}")
        if node_id in node_by_id:
            raise ValueError(f"Duplicate graph node id: {node_id}")

        is_essential = node.get("is_essential")
        if not isinstance(is_essential, bool):
            raise ValueError(f"Graph node {node_id} is_essential must be boolean.")

        can_activate_late = node.get("can_activate_late")
        if not isinstance(can_activate_late, bool):
            raise ValueError(f"Graph node {node_id} can_activate_late must be boolean.")

        raw_next_node_ids = node.get("next_node_ids")
        if not isinstance(raw_next_node_ids, list):
            raise ValueError(f"Graph node {node_id} next_node_ids must be a list.")

        next_node_ids: List[str] = []
        seen_next: Set[str] = set()
        for raw_child_id in raw_next_node_ids:
            if not isinstance(raw_child_id, str) or not raw_child_id.strip():
                raise ValueError(
                    f"Graph node {node_id} next_node_ids must contain strings only."
                )
            child_id = raw_child_id.strip()
            if child_id == node_id:
                raise ValueError(f"Graph node {node_id} contains a self-loop.")
            if child_id not in expected_set:
                raise ValueError(
                    f"Graph node {node_id} references unknown child id: {child_id}"
                )
            if child_id in seen_next:
                continue
            seen_next.add(child_id)
            next_node_ids.append(child_id)

        node_by_id[node_id] = {
            "id": node_id,
            "is_essential": is_essential,
            "can_activate_late": can_activate_late,
            "next_node_ids": next_node_ids,
        }

    missing_ids = expected_set - set(node_by_id)
    invented_ids = set(node_by_id) - expected_set
    if missing_ids or invented_ids:
        raise ValueError(
            "Graph node ids do not match KEEP target ids: "
            f"missing={sorted(missing_ids)}, invented={sorted(invented_ids)}"
        )

    normalized_nodes = [node_by_id[target_id] for target_id in expected_target_ids]
    assert_dag(normalized_nodes)
    return normalized_nodes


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


def build_graph_payload(
    source_payload: Dict[str, Any],
    nodes: List[Dict[str, Any]],
) -> Dict[str, Any]:
    return {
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


def valid_existing_output(path: Path, expected_target_ids: List[str]) -> bool:
    try:
        obj = read_json(path)
        graph = obj.get("graph")
        if not isinstance(graph, dict):
            return False
        nodes = graph.get("nodes")
        if not isinstance(nodes, list):
            return False
        normalized_nodes = normalize_graph_nodes(
            nodes,
            expected_target_ids=expected_target_ids,
        )
        return (
            graph.get("node_cnt") == len(normalized_nodes)
            and graph.get("start_node_ids") == compute_start_node_ids(normalized_nodes)
        )
    except Exception:
        return False


def generate_graph_for_payload(
    *,
    payload: Dict[str, Any],
    template_text: str,
    backend: QwenBackend,
) -> Tuple[Dict[str, Any], str, str]:
    prompt_targets = keep_targets_from_payload(payload)
    expected_target_ids = [target["target_id"] for target in prompt_targets]
    if not expected_target_ids:
        return build_graph_payload(payload, []), "", ""

    prompt = render_prompt(
        template_text,
        task_query=str(payload.get("task", "")),
        elicitation_targets=prompt_targets,
    )
    raw_output = backend.generate(SYSTEM_PROMPT, prompt)
    parsed_nodes = try_parse_json_array(raw_output)
    if parsed_nodes is None:
        raise ValueError("Model output is not a valid JSON array.")

    normalized_nodes = normalize_graph_nodes(
        parsed_nodes,
        expected_target_ids=expected_target_ids,
    )
    return build_graph_payload(payload, normalized_nodes), prompt, raw_output


def result_row(
    *,
    instance_id: Any,
    valid: bool,
    skipped: bool,
    output_path: Path,
    node_count: int,
    attempt_count: int,
    error: Optional[str],
) -> Dict[str, Any]:
    return {
        "instance_id": instance_id,
        "valid": valid,
        "skipped": skipped,
        "output_path": str(output_path),
        "node_count": node_count,
        "attempt_count": attempt_count,
        "error": error,
    }


def main() -> None:
    args = parse_args()
    input_paths = select_paths(
        list_input_paths(Path(args.input_dir)),
        args.sample_k,
        shuffle=args.shuffle,
        seed=args.seed,
    )
    template_text = read_text(args.prompt)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, Any]] = []
    pending_paths: List[Path] = []
    source_payloads: Dict[Path, Dict[str, Any]] = {}
    for input_path in input_paths:
        source_payload = read_json(input_path)
        source_payloads[input_path] = source_payload
        prompt_targets = keep_targets_from_payload(source_payload)
        expected_target_ids = [target["target_id"] for target in prompt_targets]
        instance_id = source_payload.get("instance_id", input_path.stem)
        output_path = output_dir / input_path.name
        if (
            output_path.exists()
            and not args.overwrite
            and valid_existing_output(output_path, expected_target_ids)
        ):
            output_obj = read_json(output_path)
            node_count = int((output_obj.get("graph") or {}).get("node_cnt", 0))
            results.append(
                result_row(
                    instance_id=source_payload.get("instance_id", instance_id),
                    valid=True,
                    skipped=True,
                    output_path=output_path,
                    node_count=node_count,
                    attempt_count=0,
                    error=None,
                )
            )
            print(f"Skipping instance_id={instance_id}: graph output already exists.")
            continue
        pending_paths.append(input_path)

    backend: Optional[QwenBackend] = None
    if pending_paths:
        backend = QwenBackend(
            model_name_or_path=args.model_path,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )

    total = len(input_paths)
    max_retries = max(0, args.max_retries)
    max_attempts = max_retries + 1
    for display_index, input_path in enumerate(input_paths, start=1):
        if input_path not in pending_paths:
            continue

        output_path = output_dir / input_path.name
        payload = source_payloads[input_path]
        instance_id = payload.get("instance_id", input_path.stem)
        print(f"[{display_index}/{total}] building intent elicitation graph for {instance_id}")

        last_error: Optional[str] = None
        for attempt in range(1, max_attempts + 1):
            attempt_label = (
                "initial"
                if attempt == 1
                else f"retry {attempt - 1}/{max_retries}"
            )
            try:
                assert backend is not None
                graph_payload, _prompt, _raw_output = generate_graph_for_payload(
                    payload=payload,
                    template_text=template_text,
                    backend=backend,
                )
                write_json(output_path, graph_payload)
                node_count = int(graph_payload["graph"]["node_cnt"])
                results.append(
                    result_row(
                        instance_id=graph_payload.get("instance_id", instance_id),
                        valid=True,
                        skipped=False,
                        output_path=output_path,
                        node_count=node_count,
                        attempt_count=attempt,
                        error=None,
                    )
                )
                print(
                    f"  saved graph: node_cnt={node_count}, "
                    f"attempt={attempt}/{max_attempts} ({attempt_label}), "
                    f"output={output_path}"
                )
                break
            except Exception as exc:
                last_error = str(exc)
                print(
                    f"  attempt {attempt}/{max_attempts} ({attempt_label}) failed: "
                    f"{clip(last_error, 240)}"
                )
        else:
            results.append(
                result_row(
                    instance_id=instance_id,
                    valid=False,
                    skipped=False,
                    output_path=output_path,
                    node_count=0,
                    attempt_count=max_attempts,
                    error=last_error,
                )
            )

    summary_path = output_dir / "_graph_results.jsonl"
    write_jsonl(summary_path, results)
    print(f"Done. Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
