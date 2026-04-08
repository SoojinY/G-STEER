#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from jinja2 import Template


# 이 스크립트는 PDR-Bench의 각 task를 더 단순한 질의 형태로 변환하고,
# 단순화 과정에서 빠진 의도를 missing_intent로 분리해 저장하기 위해 작성되었다.
# 이번 단계에서는 실제 C-DAG를 만들지 않고, 다음 단계에서 사용할 중간 산출물만 생성한다.
SYSTEM_PROMPT = (
    "You are a careful query simplification assistant. "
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

def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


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
    # 모델명이 Hugging Face repo id 형태일 때, 이미 내려받은 snapshot이 있으면
    # 그 경로를 직접 써서 네트워크 접근 없이 모델을 열 수 있게 한다.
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
    # 모델 응답이 항상 순수 JSON 한 덩어리로 오지 않을 수 있어서,
    # raw JSON -> ```json fenced block -> 중괄호 object 추출 순서로 복구 파싱을 시도한다.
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

    text_without_think = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    add_candidate(text_without_think)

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
        fenced_text = fenced_match.group(1).strip()
        try:
            return json.loads(fenced_text)
        except Exception:
            pass

    object_match = re.search(r"(\{.*\})", text, flags=re.DOTALL)
    if object_match:
        object_text = object_match.group(1).strip()
        try:
            return json.loads(object_text)
        except Exception:
            pass

    return None


class QwenBackend:
    # torch와 transformers import를 지연시켜 두면,
    # `--help` 확인이나 유틸 함수 테스트는 모델 환경 없이도 가능하다.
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
        # 이번 스크립트는 템플릿 프롬프트 자체에 역할과 출력 형식이 모두 담겨 있으므로
        # 별도의 system prompt 없이 user prompt만 모델에 전달한다.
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
        description="Generate simple_query and missing_intent JSON files from PDR-Bench tasks."
    )
    parser.add_argument(
        "--input",
        type=str,
        default="/lustre/soojiny/pdr-bench/data/task_data/tasks_en.jsonl",
        help="Input task jsonl file.",
    )
    parser.add_argument(
        "--prompt-path",
        type=str,
        default=str(script_dir / "prompts" / "1_query_simplification_shallow_intent.jinja2"),
        help="Prompt template path for shallow intent generation.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./cdag/simple_task",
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
    parser.add_argument(
        "--max-samples",
        type=int,
        default=-1,
        help="If positive, only process the first N tasks.",
    )
    return parser.parse_args()


def render_prompt(template_text: str, task: str) -> str:
    template = Template(template_text)
    return template.render(task=task)


def normalize_missing_intent(value: Any) -> List[str]:
    # 모델이 형식을 조금 흔들어도 최종 저장 스키마는 항상 문자열 리스트로 고정한다.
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


def normalize_output(parsed: Any) -> Dict[str, Any]:
    if not isinstance(parsed, dict):
        raise ValueError("Model output is not a valid JSON object.")

    simple_query = parsed.get("simple_query", "")
    if isinstance(simple_query, str):
        simple_query = simple_query.strip()
    else:
        simple_query = ""

    missing_intent = normalize_missing_intent(parsed.get("missing_intent", []))
    return {
        "simple_query": simple_query,
        "missing_intent": missing_intent,
    }


def build_simple_task(
    backend: QwenBackend,
    template_text: str,
    task: str,
) -> Dict[str, Any]:
    prompt = render_prompt(template_text, task)
    raw_output = backend.generate(prompt, system_prompt=SYSTEM_PROMPT)
    parsed = try_parse_json(raw_output)
    if parsed is None:
        raise ValueError(
            "Model output is not a valid JSON object. "
            f"Raw output snippet: {clip(raw_output.strip() or '<empty>')}"
        )
    return normalize_output(parsed)


def resolve_task_id(row: Dict[str, Any], index: int) -> str:
    task_id = row.get("taskid")
    if task_id is None:
        raise ValueError(f"Row {index} is missing required key 'taskid'.")
    return str(task_id)


def resolve_task(row: Dict[str, Any], index: int) -> str:
    task = row.get("task")
    if not isinstance(task, str):
        raise ValueError(f"Row {index} has non-string 'task': {task!r}")
    return task.strip()


def main() -> None:
    args = parse_args()

    rows = read_jsonl(args.input)
    if args.max_samples > 0:
        rows = rows[: args.max_samples]

    template_text = safe_read_text(args.prompt_path)
    backend = QwenBackend(
        model_name_or_path=args.model_path,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )

    for index, row in enumerate(rows, start=1):
        task_id = resolve_task_id(row, index)
        task = resolve_task(row, index)

        print(f"[{index}/{len(rows)}] generating simple_task for task_id={task_id}")
        simple_task = build_simple_task(
            backend=backend,
            template_text=template_text,
            task=task,
        )

        output_payload = {
            "task_id": int(task_id) if task_id.isdigit() else task_id,
            "task": task,
            "simple_query": simple_task["simple_query"],
            "missing_intent": simple_task["missing_intent"],
        }

        output_path = os.path.join(args.output_dir, f"{task_id}.json")
        write_json(output_path, output_payload)

    print(f"Saved {len(rows)} simple_task files to: {args.output_dir}")


if __name__ == "__main__":
    main()
