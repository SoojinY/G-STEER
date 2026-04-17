#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import build_intent_elicitation_graph as graph
from elicitation_target_generation_validation_gpt import OpenAIBackend


DEFAULT_INPUT_DIR = "/lustre/soojiny/User-DR/data/elicitation_target_valid_gpt_v2"
DEFAULT_PROMPT = (
    "/lustre/soojiny/User-DR/prompts/2_intent_elicitation_graph_construction_v2.jinja2"
)
DEFAULT_OUTPUT_DIR = "/lustre/soojiny/User-DR/data/intent_elicitation_graph_v2"
DEFAULT_GPT_MODEL = "gpt-5.4"
DEFAULT_QWEN_MODEL_PATH = "Qwen/Qwen2.5-32B-Instruct"

PROMPT_TARGET_FIELDS = [
    "target_id",
    "elicitation_target",
    "question_seed",
    "answer_seed",
    "option_hints",
    "is_essential",
]

MODEL_GRAPH_NODE_FIELDS = ["id", "can_activate_late", "next_node_ids"]
OUTPUT_GRAPH_NODE_FIELDS = ["id", "is_essential", "can_activate_late", "next_node_ids"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build v2 Intent Elicitation Graphs from v2 validated target JSON files."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--backend",
        choices=("gpt", "qwen"),
        required=True,
        help="Model backend to use for graph construction.",
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=DEFAULT_INPUT_DIR,
        help="Directory containing v2 validated {instance_id}.json files.",
    )
    parser.add_argument("--prompt", type=str, default=DEFAULT_PROMPT, help="Jinja2 prompt.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for graph {instance_id}.json outputs and run summary.",
    )
    parser.add_argument(
        "--sample-k",
        type=int,
        default=-1,
        help="Number of files to process; use a negative value for all files.",
    )
    parser.add_argument("--shuffle", action="store_true", help="Shuffle files first.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for --shuffle.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate outputs that already exist.",
    )

    parser.add_argument("--model", type=str, default=DEFAULT_GPT_MODEL, help="GPT model.")
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="OpenAI API key. Defaults to OPENAI_API_KEY.",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="OpenAI-compatible API base URL. Defaults to BASE_URL or official OpenAI.",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=4096,
        help="GPT output token budget.",
    )
    parser.add_argument(
        "--use-chat-completions",
        action="store_true",
        help="Use Chat Completions instead of the Responses API for GPT.",
    )

    parser.add_argument(
        "--model-path",
        type=str,
        default=DEFAULT_QWEN_MODEL_PATH,
        help="Qwen Hugging Face model name or local path.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=4096,
        help="Qwen generation token budget.",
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


def model_label(args: argparse.Namespace) -> str:
    if args.backend == "qwen":
        return args.model_path
    return args.model


def keep_targets_from_payload(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    targets = payload.get("elicitation_targets")
    if not isinstance(targets, list):
        raise ValueError("Input payload must include an elicitation_targets list.")

    prompt_targets: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()
    for index, target in enumerate(targets, start=1):
        if not isinstance(target, dict):
            raise ValueError(f"Target #{index} must be a JSON object.")

        target_validation = target.get("validation")
        if not isinstance(target_validation, dict):
            raise ValueError(f"Target #{index} is missing validation.")
        if target_validation.get("decision") != "KEEP":
            continue

        target_id = target.get("target_id")
        if not isinstance(target_id, str) or not target_id.strip():
            raise ValueError(f"KEEP target #{index} is missing target_id.")
        target_id = target_id.strip()
        if target_id in seen_ids:
            raise ValueError(f"Duplicate KEEP target_id: {target_id}")
        seen_ids.add(target_id)

        is_essential = target_validation.get("is_essential")
        if not isinstance(is_essential, bool):
            raise ValueError(
                f"KEEP target {target_id} validation.is_essential must be boolean."
            )

        prompt_target: Dict[str, Any] = {"target_id": target_id}
        for field in PROMPT_TARGET_FIELDS[1:]:
            if field == "is_essential":
                prompt_target[field] = is_essential
                continue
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


def essential_by_id(prompt_targets: List[Dict[str, Any]]) -> Dict[str, bool]:
    return {target["target_id"]: bool(target["is_essential"]) for target in prompt_targets}


def normalize_model_graph_nodes(
    parsed_nodes: List[Any],
    *,
    expected_target_ids: List[str],
    target_is_essential: Dict[str, bool],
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

    required_keys = set(MODEL_GRAPH_NODE_FIELDS)
    for index, node in enumerate(parsed_nodes, start=1):
        if not isinstance(node, dict):
            raise ValueError(f"Graph node #{index} must be a JSON object.")
        node_keys = set(node.keys())
        if node_keys != required_keys:
            missing = sorted(required_keys - node_keys)
            extra = sorted(node_keys - required_keys)
            raise ValueError(
                f"Graph node #{index} must contain exactly {MODEL_GRAPH_NODE_FIELDS}; "
                f"missing={missing}, extra={extra}"
            )

        node_id = normalized_node_id(node, index, expected_set, node_by_id)
        can_activate_late = normalized_can_activate_late(node, node_id)
        next_node_ids = normalized_next_node_ids(node, node_id, expected_set)

        node_by_id[node_id] = {
            "id": node_id,
            "is_essential": target_is_essential[node_id],
            "can_activate_late": can_activate_late,
            "next_node_ids": next_node_ids,
        }

    return normalized_nodes_in_input_order(node_by_id, expected_target_ids)


def normalize_existing_graph_nodes(
    nodes: List[Any],
    *,
    expected_target_ids: List[str],
    target_is_essential: Dict[str, bool],
) -> List[Dict[str, Any]]:
    expected_set = set(expected_target_ids)
    node_by_id: Dict[str, Dict[str, Any]] = {}

    if len(nodes) != len(expected_target_ids):
        raise ValueError(
            "Existing graph node count does not match KEEP target count: "
            f"{len(nodes)} != {len(expected_target_ids)}"
        )

    required_keys = set(OUTPUT_GRAPH_NODE_FIELDS)
    for index, node in enumerate(nodes, start=1):
        if not isinstance(node, dict):
            raise ValueError(f"Graph node #{index} must be a JSON object.")
        node_keys = set(node.keys())
        if node_keys != required_keys:
            missing = sorted(required_keys - node_keys)
            extra = sorted(node_keys - required_keys)
            raise ValueError(
                f"Graph node #{index} must contain exactly {OUTPUT_GRAPH_NODE_FIELDS}; "
                f"missing={missing}, extra={extra}"
            )

        node_id = normalized_node_id(node, index, expected_set, node_by_id)
        is_essential = node.get("is_essential")
        if not isinstance(is_essential, bool):
            raise ValueError(f"Graph node {node_id} is_essential must be boolean.")
        if is_essential != target_is_essential[node_id]:
            raise ValueError(
                f"Graph node {node_id} is_essential={is_essential} does not match "
                f"validation value {target_is_essential[node_id]}."
            )

        node_by_id[node_id] = {
            "id": node_id,
            "is_essential": is_essential,
            "can_activate_late": normalized_can_activate_late(node, node_id),
            "next_node_ids": normalized_next_node_ids(node, node_id, expected_set),
        }

    return normalized_nodes_in_input_order(node_by_id, expected_target_ids)


def normalized_node_id(
    node: Dict[str, Any],
    index: int,
    expected_set: Set[str],
    node_by_id: Dict[str, Dict[str, Any]],
) -> str:
    node_id = node.get("id")
    if not isinstance(node_id, str) or not node_id.strip():
        raise ValueError(f"Graph node #{index} is missing a non-empty id.")
    node_id = node_id.strip()
    if node_id not in expected_set:
        raise ValueError(f"Graph node #{index} has unknown id: {node_id}")
    if node_id in node_by_id:
        raise ValueError(f"Duplicate graph node id: {node_id}")
    return node_id


def normalized_can_activate_late(node: Dict[str, Any], node_id: str) -> bool:
    can_activate_late = node.get("can_activate_late")
    if not isinstance(can_activate_late, bool):
        raise ValueError(f"Graph node {node_id} can_activate_late must be boolean.")
    return can_activate_late


def normalized_next_node_ids(
    node: Dict[str, Any],
    node_id: str,
    expected_set: Set[str],
) -> List[str]:
    raw_next_node_ids = node.get("next_node_ids")
    if not isinstance(raw_next_node_ids, list):
        raise ValueError(f"Graph node {node_id} next_node_ids must be a list.")

    next_node_ids: List[str] = []
    seen_next: Set[str] = set()
    for raw_child_id in raw_next_node_ids:
        if not isinstance(raw_child_id, str) or not raw_child_id.strip():
            raise ValueError(f"Graph node {node_id} next_node_ids must contain strings only.")
        child_id = raw_child_id.strip()
        if child_id == node_id:
            raise ValueError(f"Graph node {node_id} contains a self-loop.")
        if child_id not in expected_set:
            raise ValueError(f"Graph node {node_id} references unknown child id: {child_id}")
        if child_id in seen_next:
            continue
        seen_next.add(child_id)
        next_node_ids.append(child_id)
    return next_node_ids


def normalized_nodes_in_input_order(
    node_by_id: Dict[str, Dict[str, Any]],
    expected_target_ids: List[str],
) -> List[Dict[str, Any]]:
    missing_ids = set(expected_target_ids) - set(node_by_id)
    invented_ids = set(node_by_id) - set(expected_target_ids)
    if missing_ids or invented_ids:
        raise ValueError(
            "Graph node ids do not match KEEP target ids: "
            f"missing={sorted(missing_ids)}, invented={sorted(invented_ids)}"
        )

    normalized_nodes = [node_by_id[target_id] for target_id in expected_target_ids]
    graph.assert_dag(normalized_nodes)
    return normalized_nodes


def valid_existing_output(
    path: Path,
    expected_target_ids: List[str],
    target_is_essential: Dict[str, bool],
) -> bool:
    try:
        obj = graph.read_json(path)
        graph_obj = obj.get("graph")
        if not isinstance(graph_obj, dict):
            return False
        nodes = graph_obj.get("nodes")
        if not isinstance(nodes, list):
            return False
        normalized_nodes = normalize_existing_graph_nodes(
            nodes,
            expected_target_ids=expected_target_ids,
            target_is_essential=target_is_essential,
        )
        return (
            graph_obj.get("node_cnt") == len(normalized_nodes)
            and graph_obj.get("start_node_ids") == graph.compute_start_node_ids(normalized_nodes)
        )
    except Exception:
        return False


def generate_graph_for_payload(
    *,
    payload: Dict[str, Any],
    template_text: str,
    backend: Any,
) -> Tuple[Dict[str, Any], str, str]:
    prompt_targets = keep_targets_from_payload(payload)
    expected_target_ids = [target["target_id"] for target in prompt_targets]
    target_is_essential = essential_by_id(prompt_targets)
    if not expected_target_ids:
        return graph.build_graph_payload(payload, []), "", ""

    prompt = graph.render_prompt(
        template_text,
        task_query=str(payload.get("task", "")),
        elicitation_targets=prompt_targets,
    )
    raw_output = backend.generate(graph.SYSTEM_PROMPT, prompt)
    parsed_nodes = graph.try_parse_json_array(raw_output)
    if parsed_nodes is None:
        raise ValueError("Model output is not a valid JSON array.")

    normalized_nodes = normalize_model_graph_nodes(
        parsed_nodes,
        expected_target_ids=expected_target_ids,
        target_is_essential=target_is_essential,
    )
    return graph.build_graph_payload(payload, normalized_nodes), prompt, raw_output


def result_row(
    *,
    instance_id: Any,
    valid: bool,
    skipped: bool,
    output_path: Path,
    backend: str,
    model: str,
    node_count: int,
    attempt_count: int,
    error: Optional[str],
) -> Dict[str, Any]:
    return {
        "instance_id": instance_id,
        "valid": valid,
        "skipped": skipped,
        "output_path": str(output_path),
        "backend": backend,
        "model": model,
        "node_count": node_count,
        "attempt_count": attempt_count,
        "error": error,
    }


def build_backend(args: argparse.Namespace) -> Any:
    if args.backend == "qwen":
        return graph.QwenBackend(
            model_name_or_path=args.model_path,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )
    return OpenAIBackend(
        model=args.model,
        api_key=args.api_key,
        base_url=args.base_url,
        max_output_tokens=args.max_output_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        use_chat_completions=args.use_chat_completions,
    )


def main() -> None:
    args = parse_args()
    input_paths = graph.select_paths(
        graph.list_input_paths(Path(args.input_dir)),
        args.sample_k,
        shuffle=args.shuffle,
        seed=args.seed,
    )
    template_text = graph.read_text(args.prompt)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = model_label(args)
    results: List[Dict[str, Any]] = []
    pending_paths: List[Path] = []
    source_payloads: Dict[Path, Dict[str, Any]] = {}
    for input_path in input_paths:
        source_payload = graph.read_json(input_path)
        source_payloads[input_path] = source_payload
        prompt_targets = keep_targets_from_payload(source_payload)
        expected_target_ids = [target["target_id"] for target in prompt_targets]
        target_is_essential = essential_by_id(prompt_targets)
        instance_id = source_payload.get("instance_id", input_path.stem)
        output_path = output_dir / input_path.name
        if (
            output_path.exists()
            and not args.overwrite
            and valid_existing_output(output_path, expected_target_ids, target_is_essential)
        ):
            output_obj = graph.read_json(output_path)
            node_count = int((output_obj.get("graph") or {}).get("node_cnt", 0))
            results.append(
                result_row(
                    instance_id=source_payload.get("instance_id", instance_id),
                    valid=True,
                    skipped=True,
                    output_path=output_path,
                    backend=args.backend,
                    model=model,
                    node_count=node_count,
                    attempt_count=0,
                    error=None,
                )
            )
            print(f"Skipping instance_id={instance_id}: graph output already exists.")
            continue
        pending_paths.append(input_path)

    backend: Optional[Any] = None
    if pending_paths:
        backend = build_backend(args)

    total = len(input_paths)
    max_retries = max(0, args.max_retries)
    max_attempts = max_retries + 1
    for display_index, input_path in enumerate(input_paths, start=1):
        if input_path not in pending_paths:
            continue

        output_path = output_dir / input_path.name
        payload = source_payloads[input_path]
        instance_id = payload.get("instance_id", input_path.stem)
        print(f"[{display_index}/{total}] building v2 intent elicitation graph for {instance_id}")

        last_error: Optional[str] = None
        for attempt in range(1, max_attempts + 1):
            attempt_label = "initial" if attempt == 1 else f"retry {attempt - 1}/{max_retries}"
            try:
                assert backend is not None
                graph_payload, _prompt, _raw_output = generate_graph_for_payload(
                    payload=payload,
                    template_text=template_text,
                    backend=backend,
                )
                graph.write_json(output_path, graph_payload)
                node_count = int(graph_payload["graph"]["node_cnt"])
                results.append(
                    result_row(
                        instance_id=graph_payload.get("instance_id", instance_id),
                        valid=True,
                        skipped=False,
                        output_path=output_path,
                        backend=args.backend,
                        model=model,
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
                    f"{graph.clip(last_error, 240)}"
                )
        else:
            results.append(
                result_row(
                    instance_id=instance_id,
                    valid=False,
                    skipped=False,
                    output_path=output_path,
                    backend=args.backend,
                    model=model,
                    node_count=0,
                    attempt_count=max_attempts,
                    error=last_error,
                )
            )

    summary_path = output_dir / "_graph_results.jsonl"
    graph.write_jsonl(summary_path, results)
    print(f"Done. V2 graph outputs saved under: {output_dir}")
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
