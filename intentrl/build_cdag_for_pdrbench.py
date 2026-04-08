#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from jinja2 import Template


# 이 스크립트는 PDR-Bench의 각 query에 대해 C-DAG를 1개씩 생성한다.
# 전체 흐름은 다음과 같다.
# 1) query row와 criteria row를 id로 조인하고,
# 2) personalization criteria를 latent_need_list로 변환한 뒤,
# 3) C-DAG 프롬프트를 렌더링하고,
# 4) 로컬 Qwen 모델을 호출해 결과를 생성하고,
# 5) 생성된 그래프를 검증한 후 저장한다.
SYSTEM_PROMPT = (
    "You are a careful clarification-graph generation assistant. "
    "Return ONLY one valid JSON object that matches the requested schema."
)

# latent_need_list는 personalization dimension의 원래 순서를 유지한다.
# 이렇게 해두면 샘플마다 프롬프트 입력 순서가 흔들리지 않아 결과를 비교하기 쉽다.
LATENT_NEED_DIMENSIONS = [
    "goal_alignment",
    "content_alignment",
    "presentation_fit",
    "actionability_practicality",
]


# PDR-Bench 입력과 출력 산출물에서 공통으로 쓰는 기본 JSONL I/O 유틸들.
def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def safe_read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def slugify(text: Any, max_len: int = 80) -> str:
    text = str(text)
    text = re.sub(r"\s+", "_", text.strip())
    text = re.sub(r"[^a-zA-Z0-9가-힣_\-]+", "", text)
    return text[:max_len] if text else "item"


def clip(text: str, n: int = 500) -> str:
    return text if len(text) <= n else text[:n] + " ..."


def try_parse_json(text: str) -> Optional[Any]:
    # 모델 출력이 항상 깔끔한 raw JSON은 아니므로,
    # raw object -> fenced ```json``` -> 정규식 기반 object 추출 순서로 파싱을 시도한다.
    text = text.strip()
    if not text:
        return None

    try:
        return json.loads(text)
    except Exception:
        pass

    fenced_match = re.search(
        r"```json\s*(.*?)```",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if fenced_match:
        try:
            return json.loads(fenced_match.group(1).strip())
        except Exception:
            pass

    object_match = re.search(r"(\{.*\})", text, flags=re.DOTALL)
    if object_match:
        try:
            return json.loads(object_match.group(1))
        except Exception:
            pass

    return None


class RunOneError(Exception):
    # 프롬프트/응답 관련 디버깅 정보를 예외와 함께 묶어둔다.
    # 이렇게 해야 실패한 샘플도 results.jsonl에 충분한 맥락과 함께 남길 수 있다.
    def __init__(
        self,
        message: str,
        *,
        latent_need_list: List[Dict[str, Any]],
        prompt: str,
        raw_output: Optional[str] = None,
    ):
        super().__init__(message)
        self.latent_need_list = latent_need_list
        self.prompt = prompt
        self.raw_output = raw_output


class QwenBackend:
    # 로컬 Hugging Face 기반의 얇은 Qwen 래퍼.
    # torch import를 지연시켜 두었기 때문에, torch가 없는 환경에서도
    # 이 파일의 나머지 유틸/검증 코드는 읽거나 테스트할 수 있다.
    def __init__(
        self,
        model_name_or_path: str,
        max_new_tokens: int = 512,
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
        # 모델이 기대하는 instruction-tuned Qwen 채팅 포맷과 맞추기 위해
        # chat template을 사용해 프롬프트를 구성한다.
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(text, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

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


def parse_args() -> argparse.Namespace:
    # shell entrypoint와 최대한 비슷한 CLI를 유지해서,
    # 영어/중국어 입력 파일만 바꿔 같은 스크립트를 재사용할 수 있게 한다.
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--intentrl-prompts",
        type=str,
        required=True,
        help="Prompt directory or prompt file path containing pdr_cdag.jinja2.",
    )
    ap.add_argument(
        "--queries",
        type=str,
        required=True,
        help="PDR-Bench query jsonl, e.g. queries150_en.jsonl",
    )
    ap.add_argument(
        "--criteria",
        type=str,
        required=True,
        help="PDR-Bench criteria jsonl, e.g. criteria150_en.jsonl",
    )
    ap.add_argument("--output-dir", type=str, required=True)
    ap.add_argument(
        "--model-path",
        type=str,
        default="Qwen/Qwen2.5-32B-Instruct",
        help="HF model name or local path",
    )
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--max-samples", type=int, default=-1)
    return ap.parse_args()


def load_queries_map(path: str) -> Dict[str, Dict[str, Any]]:
    return {str(row["id"]): row for row in read_jsonl(path)}


def load_criteria_map(path: str) -> Dict[str, Dict[str, Any]]:
    return {str(row["id"]): row for row in read_jsonl(path)}


def merge_example(
    query_row: Dict[str, Any],
    criteria_map: Dict[str, Dict[str, Any]],
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    # query 파일은 task/user identity의 기준 소스로 보고,
    # criteria 파일은 personalization signal을 보강하는 용도로 사용한다.
    example_id = str(query_row.get("id"))
    criteria_row = criteria_map.get(example_id)
    if criteria_row is None:
        return None, f"Missing criteria row for id={example_id}"

    merged = {
        "id": example_id,
        "userid": query_row.get("userid") or criteria_row.get("userid"),
        "task": query_row.get("task") or criteria_row.get("task"),
        "language": query_row.get("language") or criteria_row.get("language"),
        "query_row": query_row,
        "criteria_row": criteria_row,
    }

    if not merged["userid"]:
        return None, f"Missing userid for id={example_id}"
    if not merged["task"]:
        return None, f"Missing task for id={example_id}"

    return merged, None


def build_latent_need_list(criteria_row: Dict[str, Any]) -> List[Dict[str, Any]]:
    # PDR-Bench personalization criteria를 프롬프트 입력 형식으로 변환한다.
    # criterion -> latent_need
    # explanation -> explanation
    # weight -> dimension_weight * criterion_weight
    personalization_weights = criteria_row.get("personalization_weights", {})
    personalization_criterions = criteria_row.get("personalization_criterions", {})

    latent_need_list: List[Dict[str, Any]] = []
    for dimension in LATENT_NEED_DIMENSIONS:
        dimension_weight = float(personalization_weights.get(dimension, 0.0))
        criteria_items = personalization_criterions.get(dimension, []) or []
        for item in criteria_items:
            criterion_weight = float(item.get("weight", 0.0))
            latent_need_list.append(
                {
                    "latent_need": str(item.get("criterion", "")).strip(),
                    "explanation": str(item.get("explanation", "")).strip(),
                    "weight": dimension_weight * criterion_weight,
                }
            )
    return latent_need_list


def load_prompt_template(intentrl_prompts: str) -> str:
    # 프롬프트 디렉터리 또는 직접 파일 경로 둘 다 받을 수 있게 해서
    # 다양한 shell wrapper에서 호출하기 쉽게 한다.
    prompts_path = Path(intentrl_prompts)
    if prompts_path.is_dir():
        prompt_path = prompts_path / "pdr_cdag.jinja2"
    else:
        prompt_path = prompts_path

    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompt template not found: {prompt_path}")
    return safe_read_text(str(prompt_path))


def render_prompt(template_text: str, task: str, latent_need_list: List[Dict[str, Any]]) -> str:
    # 프롬프트에는 Python list repr이 아니라 사람이 읽기 쉬운 JSON 문자열이
    # 들어가는 편이 디버깅과 결과 해석에 유리하므로 pretty JSON으로 렌더링한다.
    template = Template(template_text)
    return template.render(
        task=task,
        latent_need_list=json.dumps(latent_need_list, ensure_ascii=False, indent=2),
    )


def parse_model_output(raw_text: str) -> Dict[str, Any]:
    # 생성 모델은 정확히 JSON object 하나를 반환해야 한다.
    parsed = try_parse_json(raw_text)
    if not isinstance(parsed, dict):
        raise ValueError("Model output is not a valid JSON object.")
    return parsed


def _collect_node_ids(nodes: List[Dict[str, Any]]) -> Set[str]:
    # 1차 검증: node id 자체가 유효한지 확인하고, 이후 edge 검증에 쓸 id 집합을 만든다.
    node_ids: Set[str] = set()
    for node in nodes:
        node_id = node.get("id")
        if not isinstance(node_id, str) or not node_id.strip():
            raise ValueError("Each node must have a non-empty string id.")
        if node_id in node_ids:
            raise ValueError(f"Duplicate node id detected: {node_id}")
        node_ids.add(node_id)
    return node_ids


def _build_adjacency(nodes: List[Dict[str, Any]], node_ids: Set[str]) -> Dict[str, List[str]]:
    # 2차 검증: option 구조를 확인하고 adjacency list를 만든다.
    # 이 단계에서 dangling edge도 함께 잡아낸다.
    adjacency: Dict[str, List[str]] = {node_id: [] for node_id in node_ids}
    for node in nodes:
        node_id = node["id"]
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
            if next_node_id not in node_ids:
                raise ValueError(
                    f"Node {node_id} points to unknown next_node_id: {next_node_id}"
                )
            adjacency[node_id].append(next_node_id)
    return adjacency


def _ensure_acyclic(adjacency: Dict[str, List[str]]) -> None:
    # DFS 기반 cycle 검사.
    # 아직 탐색 중(visiting)인 노드를 다시 만나면 DAG가 아니라는 뜻이다.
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
    # LLM은 그래프 구조만 생성하므로, 검증도 start_node_ids / nodes 기준으로만 수행한다.
    # id, user_id, root_node는 후처리에서 입력 JSON의 값을 붙인다.
    required_keys = {"start_node_ids", "nodes"}
    missing_keys = [k for k in required_keys if k not in cdag]
    if missing_keys:
        raise ValueError(f"Missing required C-DAG keys: {missing_keys}")

    start_node_ids = cdag.get("start_node_ids")
    nodes = cdag.get("nodes")
    if not isinstance(start_node_ids, list):
        raise ValueError("start_node_ids must be a list.")
    if not isinstance(nodes, list) or not nodes:
        raise ValueError("nodes must be a non-empty list.")

    node_ids = _collect_node_ids(nodes)

    for start_node_id in start_node_ids:
        if not isinstance(start_node_id, str) or start_node_id not in node_ids:
            raise ValueError(f"Invalid start_node_id: {start_node_id}")

    adjacency = _build_adjacency(nodes, node_ids)
    _ensure_acyclic(adjacency)


def attach_cdag_metadata(cdag: Dict[str, Any], example: Dict[str, Any]) -> Dict[str, Any]:
    # LLM이 생성한 순수 그래프 구조에 입력 JSON의 식별 메타데이터를 붙인다.
    return {
        "id": example["id"],
        "user_id": example["userid"],
        "root_node": example["task"],
        **cdag,
    }


def run_one(
    example: Dict[str, Any],
    template_text: str,
    backend: QwenBackend,
) -> Tuple[List[Dict[str, Any]], str, str, Dict[str, Any]]:
    # 샘플 1개에 대한 end-to-end 생성 단계.
    # 실패하더라도 재실행 없이 원인을 볼 수 있도록
    # latent_need_list, prompt, raw_output을 함께 보존한다.
    latent_need_list = build_latent_need_list(example["criteria_row"])
    prompt = render_prompt(template_text, example["task"], latent_need_list)
    raw_output: Optional[str] = None
    try:
        raw_output = backend.generate(SYSTEM_PROMPT, prompt)
        parsed_output = parse_model_output(raw_output)
        validate_cdag(parsed_output)
        parsed_output = attach_cdag_metadata(parsed_output, example)
    except Exception as exc:
        raise RunOneError(
            str(exc),
            latent_need_list=latent_need_list,
            prompt=prompt,
            raw_output=raw_output,
        ) from exc
    return latent_need_list, prompt, raw_output, parsed_output


def main() -> None:
    args = parse_args()

    # 두 입력 소스를 먼저 모두 읽고, query 파일의 원래 순서를 유지하며 순회한다.
    queries_map = load_queries_map(args.queries)
    criteria_map = load_criteria_map(args.criteria)
    query_rows = list(queries_map.values())
    if args.max_samples > 0:
        query_rows = query_rows[: args.max_samples]

    template_text = load_prompt_template(args.intentrl_prompts)
    backend = QwenBackend(
        model_name_or_path=args.model_path,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )

    output_dir = args.output_dir
    graph_dir = os.path.join(output_dir, "graphs")
    os.makedirs(graph_dir, exist_ok=True)

    results: List[Dict[str, Any]] = []
    for index, query_row in enumerate(query_rows, start=1):
        example_id = str(query_row.get("id"))
        print(f"[{index}/{len(query_rows)}] building C-DAG for id={example_id}")

        # 조인 실패는 전체 배치를 중단하지 않고 샘플 단위 실패로 처리한다.
        # 긴 오프라인 배치 실행에서는 이 편이 훨씬 다루기 쉽다.
        merged_example, merge_error = merge_example(query_row, criteria_map)
        if merge_error:
            results.append(
                {
                    "id": example_id,
                    "valid": False,
                    "error": merge_error,
                    "query_row": query_row,
                }
            )
            continue

        try:
            latent_need_list, prompt, raw_output, parsed_output = run_one(
                merged_example,
                template_text,
                backend,
            )
            # 샘플별 상세 산출물을 따로 저장해서,
            # 나중에 prompt/response 쌍을 직접 확인하거나 수동 디버깅할 수 있게 한다.
            graph_payload = {
                "id": merged_example["id"],
                "userid": merged_example["userid"],
                "language": merged_example["language"],
                "task": merged_example["task"],
                "latent_need_list": latent_need_list,
                "prompt": prompt,
                "raw_output": raw_output,
                "cdag": parsed_output,
                "valid": True,
            }
            graph_path = os.path.join(graph_dir, f"{slugify(example_id)}.json")
            write_json(graph_path, graph_payload)
            results.append(
                {
                    "id": example_id,
                    "userid": merged_example["userid"],
                    "language": merged_example["language"],
                    "valid": True,
                    "graph_path": graph_path,
                    "latent_need_count": len(graph_payload["latent_need_list"]),
                }
            )
        except RunOneError as exc:
            # 생성/검증 단계의 예상 가능한 실패는 prompt/raw output까지 함께 남긴다.
            results.append(
                {
                    "id": example_id,
                    "userid": merged_example["userid"],
                    "language": merged_example["language"],
                    "task": merged_example["task"],
                    "latent_need_list": exc.latent_need_list,
                    "prompt": exc.prompt,
                    "raw_output": exc.raw_output,
                    "valid": False,
                    "error": str(exc),
                    "query_row": merged_example["query_row"],
                    "criteria_row": merged_example["criteria_row"],
                }
            )
            print(f"  failed: {clip(str(exc), 200)}")
        except Exception as exc:
            # 예상하지 못한 예외가 나와도 배치 전체가 멈추지 않도록 마지막 안전망을 둔다.
            results.append(
                {
                    "id": example_id,
                    "userid": merged_example["userid"],
                    "language": merged_example["language"],
                    "task": merged_example["task"],
                    "latent_need_list": build_latent_need_list(merged_example["criteria_row"]),
                    "valid": False,
                    "error": str(exc),
                    "query_row": merged_example["query_row"],
                    "criteria_row": merged_example["criteria_row"],
                }
            )
            print(f"  failed: {clip(str(exc), 200)}")

    # results.jsonl은 배치 전체 요약이고,
    # graphs/*.json은 성공 샘플의 상세 산출물을 담는다.
    write_jsonl(os.path.join(output_dir, "results.jsonl"), results)
    write_json(os.path.join(output_dir, "run_config.json"), vars(args))
    print(f"Done. Outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
