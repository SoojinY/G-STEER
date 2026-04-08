#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import json
import math
import argparse
from pathlib import Path
from dataclasses import dataclass, asdict, field
from typing import Any, Dict, List, Optional, Union

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import random


SEED = 42
random.seed(SEED)
# =========================================================
# I/O utils
# =========================================================

def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def sample_rows(rows, k=5, seed=42):
    if len(rows) < k:
        raise ValueError(f"jsonl row 수({len(rows)})가 {k}보다 적습니다.")

    rng = random.Random(seed)
    sampled = rng.sample(rows, k)

    print(f">>> 샘플링된 {k}개의 row: ", end="")
    for i, row in enumerate(sampled):
        print(f"{row['id']}", end=", " if i < k-1 else "\n")
    
    return sampled

def write_jsonl(path: str, rows: List[Dict[str, Any]]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

def safe_read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

# =========================================================
# Prompt file registry
# =========================================================

class PromptRegistry:
    """
    prompts/
      00_user_query_generation
      1_query_simplification_shallow_intent
      2_deep_intent_generation
      ...
      9_summary_agent
    """
    FILES = {
        "0": "0_query_simplification",
        "1": "1_shallow_intent",
        "2": "2_deep_intent_generation",
        "3": "3_base_graph_construction",
        "4": "4_graph_expansion",
        "5": "5_proactive_agent",
        "6": "6_reward_scoring",
        "7": "7_penalty_calculation",
        "8": "8_user_simulator",
        "9": "9_summary_agent",
    }

    def __init__(self, prompts_root: str):
        self.prompts_root = Path(prompts_root)
        if not self.prompts_root.exists():
            raise FileNotFoundError(f"Prompt root not found: {prompts_root}")

        self.prompts: Dict[str, str] = {}
        for stage, fname in self.FILES.items():
            fpath = self.prompts_root / fname
            if not fpath.exists():
                raise FileNotFoundError(f"Missing prompt file: {fpath}")
            self.prompts[stage] = safe_read_text(str(fpath))

    def get(self, stage: Union[str, int]) -> str:
        stage = str(stage)
        if stage not in self.prompts:
            raise KeyError(f"Prompt stage not found: {stage}")
        return self.prompts[stage]

# =========================================================
# Qwen backend (Transformers)
# =========================================================

class QwenBackend:
    def __init__(
        self,
        model_name_or_path: str,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ):
        self.model_name_or_path = model_name_or_path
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

        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = self.tokenizer(text, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        gen_kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.temperature > 0,
            "top_p": self.top_p,
            "pad_token_id": self.tokenizer.eos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if self.temperature > 0:
            gen_kwargs["temperature"] = self.temperature

        with torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)

        input_len = inputs["input_ids"].shape[-1]
        gen_ids = outputs[0][input_len:]
        out = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        return out.strip()

def build_simple_task_input(qwen: QwenBackend, registry: PromptRegistry, task_text: str) -> str:
    prompt_template = registry.get("0")
    user_prompt = prompt_template.replace("{task}", task_text)

    system_prompt = (
        "You are a precise query simplification assistant. "
        "Follow the prompt exactly and return only valid JSON."
    )

    raw = qwen.generate(system_prompt=system_prompt, user_prompt=user_prompt)
    parsed = extract_json_object(raw)

    simple_query = parsed.get("simple_query", "")
    if isinstance(simple_query, str):
        simple_query = simple_query.strip()
    else:
        simple_query = ""

    # 모델이 빈 문자열을 내면 원본 task로 fallback
    return simple_query if simple_query else task_text

# =========================================================
# CLI
# =========================================================

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--intentrl-root", type=str, required=True,
                    help="IntentRL repo root, containing prompts/")
    ap.add_argument("--input", type=str, required=True,
                    help="PDR-Bench input jsonl")
    ap.add_argument("--task-input", type=str, required=True, default="/lustre/soojiny/intentrl/cdag/tasks.jsonl",
                    help="PDR-Bench task input jsonl")
    ap.add_argument("--output-dir", type=str, required=True)
    ap.add_argument("--model-path", type=str, default="Qwen/Qwen2.5-32B-Instruct",
                    help="HF model name or local path")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--max-samples", type=int, default=-1)
    ap.add_argument("--max-candidates", type=int, default=5)
    return ap.parse_args()


def main():
    args = parse_args()

    prompts_root = os.path.join(args.intentrl_root, "prompts")
    registry = PromptRegistry(prompts_root)

    #read input queries
    input_queries = read_jsonl(args.input)
    input_queries = sample_rows(input_queries, k=5, seed=SEED)
    

    qwen = QwenBackend(
        model_name_or_path=args.model_path,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )


    if os.path.exists(args.task_input):
        task_input = read_jsonl(args.task_input)
    else:  # generate simple task input from tasks_en.jsonl
        raw_tasks = read_jsonl("/lustre/soojiny/pdr-bench/data/task_data/tasks_en.jsonl")

        task_input = []
        for i, row in enumerate(raw_tasks):
            original_task = row.get("task", "")
            if not original_task:
                print(f"[WARN] row {i} has no 'task'; skipping simplification.")
                new_row = dict(row)
                new_row["task_input"] = ""
                task_input.append(new_row)
                continue

            simple_task = build_simple_task_input(
                qwen=qwen,
                registry=registry,
                task_text=original_task,
            )

            new_row = dict(row)
            new_row["task_input"] = simple_task
            task_input.append(new_row)

            print(f"[{i+1}/{len(raw_tasks)}] id={row.get('id', i)}")
            print(f"  original task: {original_task[:120]}{'...' if len(original_task) > 120 else ''}")
            print(f"  simple task : {simple_task[:120]}{'...' if len(simple_task) > 120 else ''}")

        write_jsonl(args.task_input, task_input)
        print(f">>> saved generated task_input jsonl to: {args.task_input}")



if __name__ == "__main__":
    main()