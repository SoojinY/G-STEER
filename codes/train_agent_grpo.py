#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Trajectory-level GRPO training for the clarification agent.

This script intentionally does not use TRL's step-level GRPOTrainer.  Each GRPO
sample here is a full clarification trajectory:

  1. Start an instance from the current online memory/profile snapshot.
  2. Sample a group of trajectories with the current policy.
  3. Score each trajectory against the offline elicitation target set.
  4. Update the policy with group-normalized trajectory advantages.
  5. Commit memory/profile updates only from the best trajectory in the group.

The implementation is deliberately conservative and reuses the inference-time
environment in codes/inference.py for parsing, slot state transitions, user
simulation, and memory retrieval formatting.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import inference as infer
from jinja2 import Template
from train_agent_sft import MODEL_ROOT, resolve_resume_checkpoint
from utils.paths import package_root


PROJECT_ROOT = package_root()
BALANCED_DIR = PROJECT_ROOT / "balanced"
DEFAULT_TARGET_DIR = PROJECT_ROOT / "data/elicitation_targets_valid"
DEFAULT_PERSONA_FILE = PROJECT_ROOT / "data/user_persona_per_instance.jsonl"
DEFAULT_AGENT_PROMPT = PROJECT_ROOT / "prompts/4_agent.jinja2"
DEFAULT_USER_SIM_PROMPT = PROJECT_ROOT / "prompts/5-2_user_simulator.jinja2"
DEFAULT_MEMORY_UPDATE_PROMPT = PROJECT_ROOT / "prompts/6_memory_prompt_update_for_inference.jinja2"
DEFAULT_TEST_SPLIT = PROJECT_ROOT / "splits/test_split_id_balanced.csv"
DEFAULT_ADAPTER_MODEL = BALANCED_DIR / "adapter/qwen3-8b-lora-agent-sft-epoch1"
DEFAULT_OUTPUT_DIR = MODEL_ROOT / "qwen3-8b-lora-agent-trajectory-grpo"
DEFAULT_ONLINE_STATE_ROOT = BALANCED_DIR / "online_grpo_memory"
DEFAULT_EMBED_MODEL = "sentence-transformers/all-mpnet-base-v2"
NO_VALUE_PROFILE = "NO_VALUE"
NO_PROFILE_UPDATE = "NO_REUSABLE_PROFILE_UPDATE"
GRPO_STATE_FILENAME = "grpo_trainer_state.pt"
OPTIMIZER_STATE_FILENAME = "optimizer.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Trajectory-level GRPO with online memory/profile commits.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument("--adapter-model", type=Path, default=DEFAULT_ADAPTER_MODEL)
    parser.add_argument(
        "--base-model",
        default=None,
        help="If omitted, read base_model_name_or_path from adapter_config.json.",
    )
    parser.add_argument(
        "--init-lora",
        action="store_true",
        help="Initialize a fresh LoRA adapter on --base-model instead of loading --adapter-model.",
    )
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--model-root", type=Path, default=MODEL_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--resume-from-checkpoint", default=None)

    parser.add_argument("--target-dir", type=Path, default=DEFAULT_TARGET_DIR)
    parser.add_argument("--persona-file", type=Path, default=DEFAULT_PERSONA_FILE)
    parser.add_argument("--agent-prompt", type=Path, default=DEFAULT_AGENT_PROMPT)
    parser.add_argument("--user-sim-prompt", type=Path, default=DEFAULT_USER_SIM_PROMPT)
    parser.add_argument("--memory-update-prompt", type=Path, default=DEFAULT_MEMORY_UPDATE_PROMPT)
    parser.add_argument("--test-split", type=Path, default=DEFAULT_TEST_SPLIT)
    parser.add_argument(
        "--split",
        default="train",
        help="Comma-separated split names: train, test, all. heldout/eval are aliases for test.",
    )
    parser.add_argument("--instance-id", action="append", default=[])
    parser.add_argument("--instance-ids", default="")
    parser.add_argument("--sample-k", type=int, default=-1)
    parser.add_argument("--shuffle", action="store_true")

    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--agent-max-new-tokens", type=int, default=1024)
    parser.add_argument("--max-step-index", type=int, default=30)
    parser.add_argument("--max-agent-retries", type=int, default=5)

    parser.add_argument("--reward-embed-model", default=DEFAULT_EMBED_MODEL)
    parser.add_argument("--reward-embed-device", default=None)
    parser.add_argument("--embedding-batch-size", type=int, default=32)
    parser.add_argument("--alpha-align", type=float, default=1.0)
    parser.add_argument("--beta-fp", type=float, default=0.3)
    parser.add_argument("--lambda-ask", type=float, default=0.04)
    parser.add_argument("--lambda-ret", type=float, default=0.01)
    parser.add_argument("--lambda-rep", type=float, default=0.08)
    parser.add_argument("--lambda-multi", type=float, default=0.08)
    parser.add_argument("--invalid-penalty", type=float, default=1.0)
    parser.add_argument("--nonstop-penalty", type=float, default=0.2)
    parser.add_argument("--repeat-sim-threshold", type=float, default=0.86)

    parser.add_argument("--user-sim-base-url", default=None)
    parser.add_argument("--user-sim-model", default="Qwen/Qwen3-32B")
    parser.add_argument("--user-sim-api-key", default="EMPTY")
    parser.add_argument("--user-sim-timeout", type=float, default=300.0)
    parser.add_argument("--user-sim-max-tokens", type=int, default=768)
    parser.add_argument("--user-sim-temperature", type=float, default=0.7)
    parser.add_argument("--user-sim-top-p", type=float, default=1.0)

    parser.add_argument(
        "--memory-judge-base-url",
        default=None,
        help="OpenAI-compatible Qwen32B endpoint. Defaults to --user-sim-base-url.",
    )
    parser.add_argument("--memory-judge-model", default="Qwen/Qwen3-32B")
    parser.add_argument("--memory-judge-api-key", default="EMPTY")
    parser.add_argument("--memory-judge-timeout", type=float, default=300.0)
    parser.add_argument("--memory-judge-max-tokens", type=int, default=384)
    parser.add_argument("--memory-judge-temperature", type=float, default=0.0)
    parser.add_argument("--memory-judge-top-p", type=float, default=1.0)
    parser.add_argument(
        "--memory-update-mode",
        choices=["judge", "heuristic", "none"],
        default="judge",
        help="How to commit best-trajectory covered slots into online memory.",
    )
    parser.add_argument("--online-memory-top-k", type=int, default=3)
    parser.add_argument("--online-memory-search-k", type=int, default=15)
    parser.add_argument("--include-same-instance-memory", action="store_true")

    parser.add_argument("--save-steps", type=int, default=10)
    parser.add_argument("--logging-steps", type=int, default=1)
    parser.add_argument("--trace-jsonl", type=Path, default=None)
    parser.add_argument("--wandb-project", default=os.environ.get("WANDB_PROJECT", ""))
    parser.add_argument("--wandb-run-name", default=os.environ.get("WANDB_NAME", ""))
    parser.add_argument("--wandb-entity", default=os.environ.get("WANDB_ENTITY", ""))
    parser.add_argument("--wandb-mode", default=os.environ.get("WANDB_MODE", ""))
    parser.add_argument(
        "--online-state-dir",
        type=Path,
        default=None,
        help=(
            "Root directory for online-only memory/profile files. Defaults to "
            "balanced/online_grpo_memory/<online-run-id>."
        ),
    )
    parser.add_argument(
        "--online-memory-jsonl",
        type=Path,
        default=None,
        help="Append committed online retrieval memories here. Defaults under --online-state-dir.",
    )
    parser.add_argument(
        "--online-memory-by-user-dir",
        type=Path,
        default=None,
        help="Append committed online memories into per-user shards for FAISS building. Defaults under --online-state-dir.",
    )
    parser.add_argument(
        "--online-profile-jsonl",
        type=Path,
        default=None,
        help="Append committed profile updates here. Defaults under --online-state-dir.",
    )
    parser.add_argument(
        "--online-profile-latest-jsonl",
        type=Path,
        default=None,
        help="Write latest profile snapshot per user here. Defaults under --online-state-dir.",
    )
    parser.add_argument(
        "--online-run-id",
        default="",
        help="Namespace used in online memory/profile ids. Defaults to a UTC timestamp.",
    )
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--mock-backends", action="store_true")
    return parser.parse_args()


def canonical_id(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return text


def read_base_model_from_adapter(adapter_model: Path) -> str:
    config_path = adapter_model / "adapter_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"adapter_config.json not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)
    base_model = config.get("base_model_name_or_path")
    if not base_model:
        raise ValueError(f"base_model_name_or_path is missing in {config_path}")
    return str(base_model)


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        obj = json.load(file)
    if not isinstance(obj, dict):
        raise ValueError(f"JSON file must contain an object: {path}")
    return obj


def read_split_ids(path: Path) -> set[str]:
    if not path.exists():
        raise FileNotFoundError(f"Split CSV does not exist: {path}")
    split_ids: set[str] = set()
    with path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            return split_ids
        instance_field = "instance id" if "instance id" in reader.fieldnames else reader.fieldnames[0]
        for row in reader:
            value = canonical_id(row.get(instance_field))
            if value:
                split_ids.add(value)
    return split_ids


def value_sort_key(value: Any) -> Tuple[int, Any]:
    text = str(value)
    if text.isdigit():
        return (0, int(text))
    return (1, text)


def requested_ids(csv_text: str, repeated_values: Sequence[str]) -> set[str]:
    requested = {canonical_id(value) for value in repeated_values if canonical_id(value)}
    for value in str(csv_text).split(","):
        value = value.strip()
        if value:
            requested.add(value)
    return requested


def selected_instance_ids(args: argparse.Namespace) -> set[str]:
    requested = requested_ids(args.instance_ids, args.instance_id)
    if requested:
        return requested

    names = {part.strip().casefold() for part in args.split.split(",") if part.strip()} or {"train"}
    test_names = {"test", "heldout", "eval", "evaluation"}
    train_names = {"train"}
    all_names = {"all", "*"}
    allowed = test_names | train_names | all_names
    unknown = names - allowed
    if unknown:
        raise ValueError(f"Unsupported split name(s): {', '.join(sorted(unknown))}.")

    all_ids = {
        path.stem
        for path in args.target_dir.glob("*.json")
        if path.is_file() and not path.name.startswith("_")
    }
    test_ids = read_split_ids(args.test_split)

    if names & all_names:
        return all_ids
    selected: set[str] = set()
    if names & train_names:
        selected.update(all_ids - test_ids)
    if names & test_names:
        selected.update(test_ids)
    return selected


def load_instances_for_training(args: argparse.Namespace) -> List[infer.InstanceData]:
    instance_ids = selected_instance_ids(args)
    instances = infer.load_instances(args.target_dir, instance_ids, sample_k=-1)
    instances = sorted(instances, key=lambda item: value_sort_key(item.instance_id))
    if args.shuffle:
        random.Random(args.seed).shuffle(instances)
    if args.sample_k >= 0:
        instances = instances[: args.sample_k]
    if not instances:
        raise ValueError("No instances selected for trajectory GRPO.")
    return instances


def load_target_sets(target_dir: Path) -> Dict[str, List[Dict[str, Any]]]:
    by_instance: Dict[str, List[Dict[str, Any]]] = {}
    for path in target_dir.glob("*.json"):
        if not path.is_file() or path.name.startswith("_"):
            continue
        payload = read_json(path)
        targets: List[Dict[str, Any]] = []
        for index, target in enumerate(payload.get("elicitation_targets", []), start=1):
            if not isinstance(target, dict):
                continue
            validation = target.get("validation")
            decision = validation.get("decision") if isinstance(validation, dict) else None
            if decision != "KEEP":
                continue
            target_id = canonical_id(target.get("target_id")) or f"e_{index:02d}"
            targets.append(
                {
                    "target_id": target_id,
                    "elicitation_target": canonical_id(target.get("elicitation_target")),
                    "criterion": canonical_id(target.get("criterion")),
                    "explanation": canonical_id(target.get("explanation")),
                    "effective_weight": float(target.get("effective_weight") or 1.0),
                }
            )
        by_instance[path.stem] = targets
    return by_instance


def json_dumps(obj: Any, *, indent: Optional[int] = None) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=indent)


def slot_text(slot: Dict[str, Any], *, include_value: bool) -> str:
    parts = [
        f"Slot: {canonical_id(slot.get('slot_name'))}",
        f"Purpose: {canonical_id(slot.get('purpose'))}",
    ]
    if include_value:
        value = canonical_id(slot.get("value"))
        if value:
            parts.append(f"Value: {value}")
    return "\n".join(parts)


def target_text(target: Dict[str, Any]) -> str:
    return "\n".join(
        part
        for part in [
            f"Elicitation target: {canonical_id(target.get('elicitation_target'))}",
            f"Criterion: {canonical_id(target.get('criterion'))}",
            f"Explanation: {canonical_id(target.get('explanation'))}",
        ]
        if part.split(":", 1)[-1].strip()
    )


def parse_json_object(text: str) -> Dict[str, Any]:
    candidates: List[str] = []
    stripped = text.strip()
    if stripped:
        candidates.append(stripped)
    first = text.find("{")
    last = text.rfind("}")
    if first >= 0 and last > first:
        candidates.append(text[first : last + 1])
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except Exception:
            continue
        if isinstance(parsed, dict):
            return parsed
    raise ValueError(f"Could not parse JSON object from model output: {text[:500]}")


def normalize_vectors(vectors: Any) -> Any:
    import numpy as np

    arr = np.asarray(vectors, dtype="float32")
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    denom = np.linalg.norm(arr, axis=1, keepdims=True)
    denom = np.maximum(denom, 1e-12)
    return arr / denom


class TextEmbeddingModel:
    def __init__(
        self,
        *,
        model_name: str,
        cache_dir: Path,
        device: Optional[str],
        batch_size: int,
    ) -> None:
        sentence_transformers = __import__("sentence_transformers")
        self.model_name = model_name
        self.batch_size = batch_size
        self.model = sentence_transformers.SentenceTransformer(
            model_name,
            cache_folder=str(cache_dir),
            device=device,
        )

    def encode(self, texts: Sequence[str]) -> Any:
        vectors = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return normalize_vectors(vectors)


@dataclass
class GenerationTrace:
    trace_id: str
    prompt_text: str
    raw_output: str
    prompt_ids: List[int]
    completion_ids: List[int]
    old_logprobs: List[float]


@dataclass
class TrajectorySample:
    row: Dict[str, Any]
    transitions: List[GenerationTrace]
    reward: float = 0.0
    reward_parts: Dict[str, Any] = field(default_factory=dict)
    advantage: float = 0.0


class PolicyBackend:
    def __init__(
        self,
        *,
        model: Any,
        tokenizer: Any,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.traces: List[GenerationTrace] = []
        self.trace_index = 0
        self.last_trace_id = ""

    def clear_traces(self) -> None:
        self.traces.clear()

    def _prompt_text(self, prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        kwargs = {"tokenize": False, "add_generation_prompt": True}
        try:
            return self.tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
        except TypeError:
            return self.tokenizer.apply_chat_template(messages, **kwargs)

    def generate(self, prompt: str) -> str:
        import torch

        was_training = self.model.training
        self.model.eval()
        prompt_text = self._prompt_text(prompt)
        inputs = self.tokenizer(prompt_text, return_tensors="pt")
        device = next(self.model.parameters()).device
        inputs = {key: value.to(device) for key, value in inputs.items()}
        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.temperature > 0,
            "top_p": self.top_p,
            "pad_token_id": self.tokenizer.eos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if self.temperature > 0:
            gen_kwargs["temperature"] = self.temperature
        else:
            gen_kwargs["top_p"] = 1.0
            gen_kwargs["top_k"] = 50
        with torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)
        input_len = inputs["input_ids"].shape[-1]
        completion_ids = outputs[0][input_len:].detach().cpu().tolist()
        raw_output = self.tokenizer.decode(completion_ids, skip_special_tokens=True).strip()
        prompt_ids = inputs["input_ids"][0].detach().cpu().tolist()
        old_logprobs = sequence_logprobs(
            model=self.model,
            token_ids=prompt_ids + completion_ids,
            prompt_len=len(prompt_ids),
            require_grad=False,
        )
        trace_id = f"policy_trace_{self.trace_index:08d}"
        self.trace_index += 1
        self.last_trace_id = trace_id
        self.traces.append(
            GenerationTrace(
                trace_id=trace_id,
                prompt_text=prompt_text,
                raw_output=raw_output,
                prompt_ids=prompt_ids,
                completion_ids=completion_ids,
                old_logprobs=old_logprobs,
            )
        )
        if was_training:
            self.model.train()
        return raw_output


def sequence_logprobs(
    *,
    model: Any,
    token_ids: Sequence[int],
    prompt_len: int,
    require_grad: bool,
) -> Any:
    import torch

    if len(token_ids) <= prompt_len:
        return [] if not require_grad else torch.empty(0, device=next(model.parameters()).device)
    device = next(model.parameters()).device
    input_ids = torch.tensor([list(token_ids[:-1])], dtype=torch.long, device=device)
    context = torch.enable_grad() if require_grad else torch.no_grad()
    with context:
        target_ids = torch.tensor(list(token_ids[1:]), dtype=torch.long, device=device)
        start = max(0, prompt_len - 1)
        end = start + (len(token_ids) - prompt_len)
        logits = model(input_ids=input_ids, use_cache=False).logits[0, start:end]
        completion_target_ids = target_ids[start:end]
        selected_logits = logits.gather(dim=-1, index=completion_target_ids[:, None]).squeeze(-1)
        completion_logprobs = selected_logits - torch.logsumexp(logits, dim=-1)
    if require_grad:
        return completion_logprobs
    return completion_logprobs.detach().cpu().float().tolist()


def attach_transitions(row: Dict[str, Any], traces: Sequence[GenerationTrace]) -> List[GenerationTrace]:
    transitions: List[GenerationTrace] = []
    used: set[int] = set()
    by_trace_id = {trace.trace_id: index for index, trace in enumerate(traces)}
    match_stats = {"trace_id": 0, "raw_output": 0, "missing": 0}
    for step in row.get("rollout", []):
        if not isinstance(step, dict) or step.get("output") is None:
            continue
        meta = step.get("meta", {}) if isinstance(step.get("meta"), dict) else {}
        trace_id = canonical_id(meta.get("trace_id"))
        if trace_id:
            index = by_trace_id.get(trace_id)
            if index is not None and index not in used:
                used.add(index)
                transitions.append(traces[index])
                match_stats["trace_id"] += 1
                continue
        raw_output = canonical_id(meta.get("last_raw_output"))
        if not raw_output:
            match_stats["missing"] += 1
            continue
        matched = False
        for index, trace in enumerate(traces):
            if index in used:
                continue
            if trace.raw_output == raw_output:
                used.add(index)
                transitions.append(trace)
                match_stats["raw_output"] += 1
                matched = True
                break
        if not matched:
            match_stats["missing"] += 1
    row["transition_match_stats"] = match_stats
    return transitions


class OnlineMemoryStore:
    def __init__(
        self,
        *,
        embedder: TextEmbeddingModel,
        top_k: int,
        search_k: int,
        exclude_same_instance: bool,
    ) -> None:
        self.embedder = embedder
        self.top_k = top_k
        self.search_k = search_k
        self.exclude_same_instance = exclude_same_instance
        self.memories_by_user: Dict[str, List[Dict[str, Any]]] = {}
        self.profiles_by_user: Dict[str, str] = {}
        self.profile_contexts_by_user: Dict[str, Dict[str, Any]] = {}

    def snapshot(self) -> "OnlineMemoryStore":
        cloned = OnlineMemoryStore(
            embedder=self.embedder,
            top_k=self.top_k,
            search_k=self.search_k,
            exclude_same_instance=self.exclude_same_instance,
        )
        cloned.memories_by_user = copy.deepcopy(self.memories_by_user)
        cloned.profiles_by_user = copy.deepcopy(self.profiles_by_user)
        cloned.profile_contexts_by_user = copy.deepcopy(self.profile_contexts_by_user)
        return cloned

    def profile_for_user(self, user_id: str) -> str:
        return self.profiles_by_user.get(user_id, NO_VALUE_PROFILE)

    def profile_context_for_user(self, user_id: str) -> Dict[str, Any]:
        context = self.profile_contexts_by_user.get(user_id)
        if context:
            return copy.deepcopy(context)
        return {
            "profile_memory": self.profile_for_user(user_id),
            "supporting_slot_ids": [],
            "supporting_slots": [],
            "confidence": "low",
        }

    def set_profile(
        self,
        user_id: str,
        profile: str,
        profile_context: Optional[Dict[str, Any]] = None,
    ) -> None:
        profile = canonical_id(profile)
        if profile and profile != NO_PROFILE_UPDATE:
            self.profiles_by_user[user_id] = profile
            if profile_context:
                self.profile_contexts_by_user[user_id] = copy.deepcopy(profile_context)

    def search(self, *, user_id: str, instance_id: str, query: str) -> List[Dict[str, Any]]:
        rows = self.memories_by_user.get(user_id, [])
        if not rows:
            return []
        query_vec = self.embedder.encode([query])[0]
        scored: List[Tuple[float, Dict[str, Any]]] = []
        for row in rows:
            if self.exclude_same_instance and canonical_id(row.get("instance_id")) == canonical_id(instance_id):
                continue
            embedding = row.get("_embedding")
            if embedding is None:
                continue
            score = float(query_vec.dot(embedding))
            scored.append((score, row))
        scored.sort(key=lambda item: item[0], reverse=True)
        compact: List[Dict[str, Any]] = []
        for score, row in scored[: self.search_k]:
            compact.append(
                {
                    "slot_name": canonical_id(row.get("slot_name")),
                    "purpose": canonical_id(row.get("purpose")),
                    "value": canonical_id(row.get("value")),
                    "score": score,
                    "memory_id": canonical_id(row.get("memory_id")),
                }
            )
            if len(compact) >= self.top_k:
                break
        return compact

    def add_memories(self, rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        clean_rows: List[Dict[str, Any]] = []
        texts: List[str] = []
        existing_ids = {
            canonical_id(row.get("memory_id"))
            for user_rows in self.memories_by_user.values()
            for row in user_rows
        }
        for row in rows:
            memory_id = canonical_id(row.get("memory_id"))
            if not memory_id or memory_id in existing_ids:
                continue
            text = canonical_id(row.get("text"))
            if not text:
                text = slot_text(row, include_value=True)
                row = dict(row)
                row["text"] = text
            clean_rows.append(dict(row))
            texts.append(text)
            existing_ids.add(memory_id)
        if not clean_rows:
            return []
        vectors = self.embedder.encode(texts)
        committed_rows: List[Dict[str, Any]] = []
        for row, vector in zip(clean_rows, vectors):
            row["_embedding"] = vector
            user_id = canonical_id(row.get("user_id"))
            self.memories_by_user.setdefault(user_id, []).append(row)
            committed_rows.append(row)
        return committed_rows


class OpenAICompatibleChatBackend:
    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str,
        timeout: float,
        max_tokens: int,
        temperature: float,
        top_p: float,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        try:
            return self._post(payload)
        except RuntimeError as exc:
            if "chat_template_kwargs" not in str(exc):
                raise
            payload.pop("chat_template_kwargs", None)
            return self._post(payload)

    def _post(self, payload: Dict[str, Any]) -> str:
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"OpenAI-compatible HTTP error {exc.code}: {detail}") from exc
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise RuntimeError(f"OpenAI-compatible response has no choices: {data}")
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError(f"OpenAI-compatible response has no message content: {data}")
        return infer.strip_thinking_text(content).strip()


class MemoryProfileUpdater:
    def __init__(
        self,
        *,
        mode: str,
        prompt_path: Path,
        backend: Optional[OpenAICompatibleChatBackend],
    ) -> None:
        self.mode = mode
        self.backend = backend
        self.template = Template(prompt_path.read_text(encoding="utf-8"))

    def update(
        self,
        *,
        instance: infer.InstanceData,
        trajectory: Dict[str, Any],
        current_profile: str,
        current_profile_context: Dict[str, Any],
        global_step: int,
        generation_index: Any,
        run_id: str,
    ) -> Tuple[List[Dict[str, Any]], Optional[str], Dict[str, Any]]:
        covered_slots = final_covered_slots(trajectory)
        if self.mode == "none" or not covered_slots:
            return [], None, {"mode": self.mode, "selected": 0, "selected_slot_ids": []}
        if self.mode == "heuristic":
            memories = [
                memory_row_from_slot(
                    instance=instance,
                    slot=slot,
                    source="heuristic",
                    index=index,
                    profile_candidate=False,
                    global_step=global_step,
                    generation_index=generation_index,
                    run_id=run_id,
                )
                for index, slot in enumerate(covered_slots, start=1)
            ]
            return memories, None, {
                "mode": "heuristic",
                "selected": len(memories),
                "selected_slot_ids": [canonical_id(slot.get("slot_id")) for slot in covered_slots],
            }
        if self.backend is None:
            raise ValueError("--memory-update-mode=judge requires --memory-judge-base-url or --user-sim-base-url.")

        user_prompt = self.template.render(
            current_profile=current_profile or NO_VALUE_PROFILE,
            current_profile_context_json=json_dumps(current_profile_context, indent=2),
            user_task=instance.task,
            user_id=instance.user_id,
            instance_id=instance.instance_id,
            dialogue_history_json=json_dumps(trajectory.get("dialogue_history", []), indent=2),
            covered_slots_json=json_dumps(covered_slots, indent=2),
        ).strip()
        system_prompt = (
            "You are a careful online memory update assistant. "
            "Return ONLY one valid JSON object matching the requested schema."
        )
        raw = self.backend.generate(system_prompt, user_prompt)
        parsed = parse_json_object(raw)
        memories, profile, debug = self._normalize_judge_output(
            parsed=parsed,
            instance=instance,
            covered_slots=covered_slots,
            global_step=global_step,
            generation_index=generation_index,
            run_id=run_id,
            current_profile_context=current_profile_context,
        )
        debug["raw_output"] = raw
        return memories, profile, debug

    def _normalize_judge_output(
        self,
        *,
        parsed: Dict[str, Any],
        instance: infer.InstanceData,
        covered_slots: Sequence[Dict[str, Any]],
        global_step: int,
        generation_index: Any,
        run_id: str,
        current_profile_context: Dict[str, Any],
    ) -> Tuple[List[Dict[str, Any]], Optional[str], Dict[str, Any]]:
        by_slot_id = {canonical_id(slot.get("slot_id")): slot for slot in covered_slots}
        previous_support_aliases = previous_profile_support_aliases(current_profile_context)
        selected = parsed.get("selected_slot_ids", [])
        if not isinstance(selected, list):
            raise ValueError("memory updater selected_slot_ids must be a list.")
        selected_slot_ids: List[str] = []
        seen_slot_ids: set[str] = set()
        for item in selected:
            slot_id = canonical_id(item)
            if not slot_id:
                continue
            if slot_id not in by_slot_id:
                raise ValueError(f"selected_slot_ids references unknown covered slot_id={slot_id!r}.")
            if slot_id in seen_slot_ids:
                continue
            selected_slot_ids.append(slot_id)
            seen_slot_ids.add(slot_id)

        profile_obj = parsed.get("profile_update")
        profile: Optional[str] = None
        supporting_slot_ids: List[str] = []
        invalid_supporting_slot_ids: List[str] = []
        confidence = "low"
        if isinstance(profile_obj, dict):
            candidate = canonical_id(profile_obj.get("profile_memory"))
            if candidate and candidate != NO_PROFILE_UPDATE:
                profile = candidate
                raw_supporting = profile_obj.get("supporting_slot_ids", [])
                if not isinstance(raw_supporting, list):
                    raise ValueError("profile_update.supporting_slot_ids must be a list.")
                for item in raw_supporting:
                    slot_id = canonical_id(item)
                    if not slot_id:
                        continue
                    if slot_id in seen_slot_ids:
                        normalized_support_id = slot_id
                    else:
                        normalized_support_id = previous_support_aliases.get(slot_id)
                    if not normalized_support_id:
                        invalid_supporting_slot_ids.append(slot_id)
                        continue
                    if normalized_support_id not in supporting_slot_ids:
                        supporting_slot_ids.append(normalized_support_id)
                confidence = canonical_id(profile_obj.get("confidence")).casefold() or "medium"
                if confidence not in {"high", "medium", "low"}:
                    confidence = "medium"

        rows: List[Dict[str, Any]] = []
        for index, slot_id in enumerate(selected_slot_ids, start=1):
            slot = by_slot_id[slot_id]
            rows.append(
                memory_row_from_slot(
                    instance=instance,
                    slot=slot,
                    source="judge",
                    index=index,
                    profile_candidate=slot_id in supporting_slot_ids,
                    global_step=global_step,
                    generation_index=generation_index,
                    run_id=run_id,
                )
            )

        return rows, profile, {
            "mode": "judge",
            "selected": len(rows),
            "selected_slot_ids": selected_slot_ids,
            "profile_updated": bool(profile),
            "profile_supporting_slot_ids": supporting_slot_ids,
            "invalid_profile_supporting_slot_ids": invalid_supporting_slot_ids,
            "profile_confidence": confidence,
        }


def memory_row_from_slot(
    *,
    instance: infer.InstanceData,
    slot: Dict[str, Any],
    source: str,
    index: int,
    profile_candidate: bool,
    global_step: Optional[int] = None,
    generation_index: Any = None,
    run_id: str = "",
    override_value: str = "",
    override_text: str = "",
    reason: str = "",
) -> Dict[str, Any]:
    slot_id = canonical_id(slot.get("slot_id")) or f"s_{index:02d}"
    value = override_value or canonical_id(slot.get("value"))
    if global_step is not None and run_id:
        memory_id = (
            f"online_grpo:{run_id}:{instance.user_id}:{instance.instance_id}:"
            f"step_{global_step}:gen_{canonical_id(generation_index) or 'na'}:{slot_id}"
        )
    else:
        memory_id = f"online_grpo:{instance.user_id}:{instance.instance_id}:{slot_id}"
    row = {
        "memory_id": memory_id,
        "user_id": instance.user_id,
        "instance_id": instance.instance_id,
        "slot_id": slot_id,
        "slot_name": canonical_id(slot.get("slot_name")),
        "purpose": canonical_id(slot.get("purpose")),
        "value": value,
        "source": canonical_id(slot.get("source")) or source,
        "run_id": run_id,
        "global_step": global_step,
        "generation_index": generation_index,
        "profile_candidate": profile_candidate,
        "judge_reason": reason,
    }
    row["text"] = override_text or slot_text(row, include_value=True)
    return row


def profile_support_ref(instance_id: Any, slot_id: Any) -> str:
    instance_text = canonical_id(instance_id) or "unknown_instance"
    slot_text_value = canonical_id(slot_id) or "unknown_slot"
    return f"{instance_text}:{slot_text_value}"


def previous_profile_support_aliases(current_profile_context: Dict[str, Any]) -> Dict[str, str]:
    aliases: Dict[str, str] = {}
    for value in current_profile_context.get("supporting_slot_ids", []):
        support_id = canonical_id(value)
        if support_id:
            aliases[support_id] = support_id
    for slot in current_profile_context.get("supporting_slots", []):
        if not isinstance(slot, dict):
            continue
        support_id = canonical_id(slot.get("supporting_slot_id"))
        if not support_id:
            support_id = profile_support_ref(slot.get("instance_id"), slot.get("slot_id"))
        if not support_id:
            continue
        aliases[support_id] = support_id
        memory_id = canonical_id(slot.get("memory_id"))
        if memory_id:
            aliases[memory_id] = support_id
    return aliases


def compact_profile_supporting_slot(row: Dict[str, Any], *, support_id: str = "") -> Dict[str, Any]:
    slot_id = canonical_id(row.get("slot_id"))
    instance_id = row.get("instance_id")
    return {
        "supporting_slot_id": support_id or profile_support_ref(instance_id, slot_id),
        "instance_id": json_compatible_id(instance_id),
        "slot_id": slot_id,
        "memory_id": canonical_id(row.get("memory_id")),
        "slot_name": canonical_id(row.get("slot_name")),
        "purpose": canonical_id(row.get("purpose")),
        "value": canonical_id(row.get("value")),
    }


def build_profile_context_from_update(
    *,
    instance: infer.InstanceData,
    profile: str,
    selected_memory_rows: Sequence[Dict[str, Any]],
    memory_debug: Dict[str, Any],
    current_profile_context: Dict[str, Any],
) -> Dict[str, Any]:
    previous_slots: Dict[str, Dict[str, Any]] = {}
    for slot in current_profile_context.get("supporting_slots", []):
        if not isinstance(slot, dict):
            continue
        support_id = canonical_id(slot.get("supporting_slot_id"))
        if support_id:
            previous_slots[support_id] = copy.deepcopy(slot)

    current_slots: Dict[str, Dict[str, Any]] = {}
    for row in selected_memory_rows:
        slot_id = canonical_id(row.get("slot_id"))
        if not slot_id:
            continue
        current_slots[slot_id] = compact_profile_supporting_slot(
            row,
            support_id=profile_support_ref(instance.instance_id, slot_id),
        )

    supporting_slot_ids: List[str] = []
    supporting_slots: List[Dict[str, Any]] = []
    for raw_id in memory_debug.get("profile_supporting_slot_ids", []):
        support_id = canonical_id(raw_id)
        if not support_id:
            continue
        if support_id in current_slots:
            slot = current_slots[support_id]
        elif support_id in previous_slots:
            slot = previous_slots[support_id]
        else:
            continue
        normalized_id = canonical_id(slot.get("supporting_slot_id"))
        if not normalized_id or normalized_id in supporting_slot_ids:
            continue
        supporting_slot_ids.append(normalized_id)
        supporting_slots.append(slot)

    confidence = canonical_id(memory_debug.get("profile_confidence")).casefold() or "medium"
    if confidence not in {"high", "medium", "low"}:
        confidence = "medium"
    return {
        "profile_memory": profile,
        "supporting_slot_ids": supporting_slot_ids,
        "supporting_slots": supporting_slots,
        "confidence": confidence,
    }


def final_covered_slots(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    slots = row.get("final_active_slots")
    if not isinstance(slots, list):
        rollout = row.get("rollout")
        if isinstance(rollout, list) and rollout:
            last_step = rollout[-1]
            slots = last_step.get("input", {}).get("active_slots", []) if isinstance(last_step, dict) else []
        else:
            slots = []
    return [
        copy.deepcopy(slot)
        for slot in slots
        if isinstance(slot, dict)
        and slot.get("state") == "covered"
        and canonical_id(slot.get("value"))
    ]


def parse_raw_target_slot_count(raw_output: str) -> int:
    match = re.search(r"(?im)^target_slot_ids:\s*(.+)$", raw_output)
    if not match:
        return 0
    refs = infer.parse_slot_refs(match.group(1))
    return len(refs)


def is_multi_intent_question(action: str) -> bool:
    question_count = action.count("?")
    if question_count > 1:
        return True
    lowered = action.casefold()
    independent_markers = [
        " and are there ",
        " and what ",
        " and which ",
        " as well as ",
        "also,",
    ]
    return any(marker in lowered for marker in independent_markers)


def max_pairwise_similarity(embedder: TextEmbeddingModel, text: str, previous: Sequence[str]) -> float:
    if not text or not previous:
        return 0.0
    vectors = embedder.encode([text] + list(previous))
    query = vectors[0]
    return max(float(query.dot(vector)) for vector in vectors[1:])


def constraint_counts(
    *,
    row: Dict[str, Any],
    embedder: TextEmbeddingModel,
    repeat_sim_threshold: float,
) -> Dict[str, int]:
    rep = 0
    multi = 0
    previous_questions: List[str] = []

    for step in row.get("rollout", []):
        if not isinstance(step, dict):
            continue
        output = step.get("output")
        if not isinstance(output, dict):
            continue
        execute = output.get("execute") if isinstance(output.get("execute"), dict) else {}
        execute_type = canonical_id(execute.get("type")).upper()
        target_slot_ids = [canonical_id(value) for value in execute.get("target_slot_ids", []) if canonical_id(value)]
        active_by_id = {
            canonical_id(slot.get("slot_id")): slot
            for slot in step.get("input", {}).get("active_slots", [])
            if isinstance(slot, dict)
        }

        if execute_type == "RETRIEVE":
            for slot_id in target_slot_ids:
                slot = active_by_id.get(slot_id)
                if slot is None:
                    continue
                if slot.get("memory_check") == "checked" or slot.get("state") == "covered":
                    rep += 1
            continue

        if execute_type != "ASK":
            continue

        action = canonical_id(execute.get("action"))
        raw_output = canonical_id(step.get("meta", {}).get("last_raw_output"))
        if parse_raw_target_slot_count(raw_output) > 1 or is_multi_intent_question(action):
            multi += 1

        for slot_id in target_slot_ids:
            slot = active_by_id.get(slot_id)
            if slot is not None and slot.get("ask_check") == "asked":
                rep += 1

        if max_pairwise_similarity(embedder, action, previous_questions) >= repeat_sim_threshold:
            rep += 1
        previous_questions.append(action)
    return {"rep": rep, "multi": multi}


def best_alignment_matching(scores: Sequence[Sequence[float]]) -> List[Tuple[int, int]]:
    n_targets = len(scores)
    n_slots = len(scores[0]) if n_targets else 0
    memo: Dict[Tuple[int, int], Tuple[float, List[Tuple[int, int]]]] = {}

    def dp(target_index: int, used_mask: int) -> Tuple[float, List[Tuple[int, int]]]:
        if target_index >= n_targets:
            return 0.0, []
        key = (target_index, used_mask)
        if key in memo:
            return memo[key]
        best_score, best_pairs = dp(target_index + 1, used_mask)
        for slot_index in range(n_slots):
            if used_mask & (1 << slot_index):
                continue
            score = float(scores[target_index][slot_index])
            if score <= 0:
                continue
            suffix_score, suffix_pairs = dp(target_index + 1, used_mask | (1 << slot_index))
            candidate_score = score + suffix_score
            if candidate_score > best_score:
                best_score = candidate_score
                best_pairs = [(target_index, slot_index)] + suffix_pairs
        memo[key] = (best_score, best_pairs)
        return memo[key]

    return dp(0, 0)[1]


def alignment_reward(
    *,
    targets: Sequence[Dict[str, Any]],
    covered_slots: Sequence[Dict[str, Any]],
    embedder: TextEmbeddingModel,
) -> Tuple[float, float, Dict[str, Any]]:
    if not targets:
        return 0.0, 0.0, {"matched_pairs": [], "target_count": 0, "covered_count": len(covered_slots)}
    if not covered_slots:
        return 0.0, 0.0, {"matched_pairs": [], "target_count": len(targets), "covered_count": 0}

    target_vectors = embedder.encode([target_text(target) for target in targets])
    slot_vectors = embedder.encode([slot_text(slot, include_value=False) for slot in covered_slots])
    scores_matrix = target_vectors.dot(slot_vectors.T)
    scores_matrix = scores_matrix.clip(min=0.0)
    pairs = best_alignment_matching(scores_matrix.tolist())

    weights = [float(target.get("effective_weight") or 1.0) for target in targets]
    weight_sum = sum(weights) or 1.0
    coverage = sum(weights[i] * float(scores_matrix[i][j]) for i, j in pairs) / weight_sum

    matched_quality = {j: float(scores_matrix[i][j]) for i, j in pairs}
    fp = sum(1.0 - matched_quality.get(j, 0.0) for j in range(len(covered_slots))) / max(1, len(targets))

    debug_pairs = [
        {
            "target_id": canonical_id(targets[i].get("target_id")),
            "slot_id": canonical_id(covered_slots[j].get("slot_id")),
            "score": float(scores_matrix[i][j]),
        }
        for i, j in pairs
    ]
    return coverage, fp, {
        "matched_pairs": debug_pairs,
        "target_count": len(targets),
        "covered_count": len(covered_slots),
    }


def trajectory_reward(
    *,
    row: Dict[str, Any],
    targets: Sequence[Dict[str, Any]],
    embedder: TextEmbeddingModel,
    args: argparse.Namespace,
) -> Tuple[float, Dict[str, Any]]:
    covered_slots = final_covered_slots(row)
    coverage, fp, align_debug = alignment_reward(
        targets=targets,
        covered_slots=covered_slots,
        embedder=embedder,
    )
    action_types = [
        canonical_id(step.get("output", {}).get("execute", {}).get("type")).upper()
        for step in row.get("rollout", [])
        if isinstance(step, dict) and isinstance(step.get("output"), dict)
    ]
    ask_count = sum(1 for action in action_types if action == "ASK")
    ret_count = sum(1 for action in action_types if action == "RETRIEVE")
    constraints = constraint_counts(
        row=row,
        embedder=embedder,
        repeat_sim_threshold=args.repeat_sim_threshold,
    )

    reward = args.alpha_align * coverage - args.beta_fp * fp
    reward -= args.lambda_ask * ask_count
    reward -= args.lambda_ret * ret_count
    reward -= args.lambda_rep * constraints["rep"]
    reward -= args.lambda_multi * constraints["multi"]
    if row.get("final_status") == "agent_invalid_output":
        reward -= args.invalid_penalty
    elif row.get("final_status") != "stopped":
        reward -= args.nonstop_penalty

    parts = {
        "reward": reward,
        "coverage": coverage,
        "false_positive": fp,
        "ask_count": ask_count,
        "retrieve_count": ret_count,
        "constraints": constraints,
        "final_status": row.get("final_status"),
        **align_debug,
    }
    return reward, parts


def compute_advantages(samples: Sequence[TrajectorySample]) -> None:
    rewards = [sample.reward for sample in samples]
    mean = sum(rewards) / max(1, len(rewards))
    variance = sum((reward - mean) ** 2 for reward in rewards) / max(1, len(rewards))
    std = math.sqrt(variance)
    denom = std if std > 1e-6 else 1.0
    for sample in samples:
        sample.advantage = (sample.reward - mean) / denom


def grpo_update(
    *,
    model: Any,
    optimizer: Any,
    samples: Sequence[TrajectorySample],
    clip_eps: float,
    grad_clip: float,
) -> Dict[str, float]:
    import torch

    work_items: List[Tuple[float, GenerationTrace, int]] = []
    token_count = 0
    for sample in samples:
        advantage = float(sample.advantage)
        for transition in sample.transitions:
            if not transition.completion_ids or not transition.old_logprobs:
                continue
            min_len = min(len(transition.completion_ids), len(transition.old_logprobs))
            if min_len <= 0:
                continue
            work_items.append((advantage, transition, min_len))
            token_count += min_len

    transition_count = len(work_items)
    if not work_items:
        return {"loss": 0.0, "transitions": 0.0, "tokens": 0.0}

    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss_total = 0.0
    for advantage, transition, min_len in work_items:
        new_logprobs = sequence_logprobs(
            model=model,
            token_ids=transition.prompt_ids + transition.completion_ids,
            prompt_len=len(transition.prompt_ids),
            require_grad=True,
        )
        old_logprobs = torch.tensor(
            transition.old_logprobs,
            dtype=new_logprobs.dtype,
            device=new_logprobs.device,
        )
        new_logprobs = new_logprobs[:min_len]
        old_logprobs = old_logprobs[:min_len]
        ratio = torch.exp(new_logprobs - old_logprobs)
        adv = torch.tensor(advantage, dtype=new_logprobs.dtype, device=new_logprobs.device)
        unclipped = ratio * adv
        clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
        loss = -torch.minimum(unclipped, clipped).mean()
        loss_total += float(loss.detach().cpu())
        (loss / transition_count).backward()

    if grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    return {
        "loss": loss_total / max(1, transition_count),
        "transitions": float(transition_count),
        "tokens": float(token_count),
    }


def torch_load(path: Path, **kwargs: Any) -> Any:
    import torch

    try:
        return torch.load(path, weights_only=False, **kwargs)
    except TypeError:
        return torch.load(path, **kwargs)


def atomic_torch_save(obj: Any, path: Path) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp_path)
    tmp_path.replace(path)


def checkpoint_step_from_path(path: Path) -> int:
    match = re.search(r"checkpoint-(\d+)$", path.name)
    if not match:
        return 0
    return int(match.group(1))


def capture_rng_state() -> Dict[str, Any]:
    import torch

    state: Dict[str, Any] = {
        "python": random.getstate(),
        "torch": torch.random.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Dict[str, Any]) -> None:
    import torch

    python_state = state.get("python")
    if python_state is not None:
        random.setstate(python_state)
    torch_state = state.get("torch")
    if torch_state is not None:
        torch.random.set_rng_state(torch_state)
    cuda_state = state.get("cuda")
    if cuda_state is not None and torch.cuda.is_available():
        current_device_count = torch.cuda.device_count()
        if isinstance(cuda_state, (list, tuple)):
            saved_device_count = len(cuda_state)
            if saved_device_count > current_device_count:
                print(
                    "warning: checkpoint has CUDA RNG state for "
                    f"{saved_device_count} devices, but only {current_device_count} "
                    "CUDA devices are visible; restoring the visible subset",
                    flush=True,
                )
                cuda_state = list(cuda_state[:current_device_count])
            elif saved_device_count < current_device_count:
                print(
                    "warning: checkpoint has CUDA RNG state for "
                    f"{saved_device_count} devices, but {current_device_count} "
                    "CUDA devices are visible; restoring available states",
                    flush=True,
                )
        try:
            torch.cuda.set_rng_state_all(cuda_state)
        except (IndexError, RuntimeError) as exc:
            print(f"warning: failed to restore CUDA RNG state ({exc}); continuing", flush=True)


def save_checkpoint(
    model: Any,
    tokenizer: Any,
    output_dir: Path,
    step: int,
    *,
    optimizer: Any,
    instance_cursor: int,
    online_run_id: str,
    online_state_dir: Path,
) -> None:
    ckpt_dir = output_dir / f"checkpoint-{step}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)
    atomic_torch_save(optimizer.state_dict(), ckpt_dir / OPTIMIZER_STATE_FILENAME)
    atomic_torch_save(
        {
            "global_step": step,
            "instance_cursor": instance_cursor,
            "online_run_id": online_run_id,
            "online_state_dir": str(online_state_dir),
            "rng_state": capture_rng_state(),
        },
        ckpt_dir / GRPO_STATE_FILENAME,
    )
    print(f"saved checkpoint to {ckpt_dir}", flush=True)


def load_resume_training_state(
    *,
    checkpoint_dir: Path,
    optimizer: Any,
) -> Tuple[int, int, Dict[str, Any]]:
    state_path = checkpoint_dir / GRPO_STATE_FILENAME
    optimizer_path = checkpoint_dir / OPTIMIZER_STATE_FILENAME
    fallback_step = checkpoint_step_from_path(checkpoint_dir)
    global_step = fallback_step
    instance_cursor = fallback_step
    state: Dict[str, Any] = {}

    if state_path.exists():
        loaded_state = torch_load(state_path, map_location="cpu")
        if isinstance(loaded_state, dict):
            state = loaded_state
            global_step = int(state.get("global_step") or fallback_step)
            instance_cursor = int(state.get("instance_cursor") or global_step)
            rng_state = state.get("rng_state")
            if isinstance(rng_state, dict):
                restore_rng_state(rng_state)
        else:
            print(f"warning: unexpected GRPO trainer state in {state_path}", flush=True)
    else:
        print(
            f"warning: {state_path} not found; resuming adapter weights only from step {fallback_step}",
            flush=True,
        )

    if optimizer_path.exists():
        optimizer.load_state_dict(torch_load(optimizer_path, map_location="cpu"))
    else:
        print(f"warning: {optimizer_path} not found; optimizer state starts fresh", flush=True)

    return global_step, instance_cursor, state


def build_model_and_tokenizer(args: argparse.Namespace) -> Tuple[Any, Any, str]:
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if args.init_lora:
        base_model = args.base_model or "Qwen/Qwen3-8B"
    else:
        base_model = args.base_model or read_base_model_from_adapter(args.adapter_model)
    tokenizer_source = base_model
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_source,
        cache_dir=args.model_root,
        trust_remote_code=True,
    )
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.padding_side = "left"

    model_kwargs = {
        "cache_dir": args.model_root,
        "trust_remote_code": True,
        "torch_dtype": torch.bfloat16,
    }
    if args.load_in_4bit and torch.cuda.is_available():
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model_kwargs["device_map"] = {"": int(os.environ.get("LOCAL_RANK", "0"))}

    model = AutoModelForCausalLM.from_pretrained(base_model, **model_kwargs)
    if torch.cuda.is_available() and not args.load_in_4bit:
        model = model.cuda()
    model.config.use_cache = False
    if args.load_in_4bit and torch.cuda.is_available():
        try:
            model = prepare_model_for_kbit_training(
                model,
                gradient_checkpointing_kwargs={"use_reentrant": False},
            )
        except TypeError:
            model = prepare_model_for_kbit_training(model)
    try:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        model.gradient_checkpointing_enable()
    if args.init_lora:
        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        )
        model = get_peft_model(model, lora_config)
    else:
        model = PeftModel.from_pretrained(model, args.adapter_model, is_trainable=True)
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.pad_token_id = tokenizer.pad_token_id
        model.generation_config.eos_token_id = tokenizer.eos_token_id
    model.print_trainable_parameters()
    return model, tokenizer, base_model


def build_user_backend(args: argparse.Namespace) -> Any:
    if args.mock_backends:
        return infer.MockUserBackend()
    if not args.user_sim_base_url:
        raise ValueError("--user-sim-base-url is required unless --mock-backends is set.")
    return infer.OpenAIChatBackend(
        base_url=args.user_sim_base_url,
        model=args.user_sim_model,
        api_key=args.user_sim_api_key,
        timeout=args.user_sim_timeout,
        max_tokens=args.user_sim_max_tokens,
        temperature=args.user_sim_temperature,
        top_p=args.user_sim_top_p,
    )


def build_memory_updater(args: argparse.Namespace) -> MemoryProfileUpdater:
    backend: Optional[OpenAICompatibleChatBackend] = None
    base_url = args.memory_judge_base_url or args.user_sim_base_url
    if args.memory_update_mode == "judge":
        if not base_url and not args.mock_backends:
            raise ValueError("--memory-update-mode=judge requires a Qwen32B-compatible base URL.")
        if args.mock_backends:
            return MemoryProfileUpdater(mode="heuristic", prompt_path=args.memory_update_prompt, backend=None)
        backend = OpenAICompatibleChatBackend(
            base_url=base_url,
            model=args.memory_judge_model,
            api_key=args.memory_judge_api_key,
            timeout=args.memory_judge_timeout,
            max_tokens=args.memory_judge_max_tokens,
            temperature=args.memory_judge_temperature,
            top_p=args.memory_judge_top_p,
        )
    return MemoryProfileUpdater(mode=args.memory_update_mode, prompt_path=args.memory_update_prompt, backend=backend)


def rollout_group(
    *,
    instance: infer.InstanceData,
    persona: str,
    policy_backend: PolicyBackend,
    user_backend: Any,
    memory_snapshot: OnlineMemoryStore,
    agent_template: str,
    user_template: str,
    args: argparse.Namespace,
) -> List[TrajectorySample]:
    samples: List[TrajectorySample] = []
    rollout_args = argparse.Namespace(
        max_step_index=args.max_step_index,
        max_agent_retries=args.max_agent_retries,
    )
    profile = memory_snapshot.profile_for_user(instance.user_id)
    for generation_index in range(args.num_generations):
        policy_backend.clear_traces()
        trajectory_start = time.perf_counter()
        row = infer.rollout_instance(
            instance=instance,
            profile=profile,
            profile_source_instance_id=None,
            persona=persona,
            agent_template=agent_template,
            user_template=user_template,
            agent_backend=policy_backend,
            user_backend=user_backend,
            searcher=memory_snapshot,
            args=rollout_args,
        )
        trajectory_seconds = time.perf_counter() - trajectory_start
        transitions = attach_transitions(row, policy_backend.traces)
        row["generation_index"] = generation_index
        row["memory_profile_snapshot"] = profile
        row["trajectory_seconds"] = trajectory_seconds
        print(
            f"  trajectory gen={generation_index} "
            f"seconds={trajectory_seconds:.2f} "
            f"minutes={trajectory_seconds / 60.0:.2f} "
            f"steps={len(row.get('rollout', []))} "
            f"status={row.get('final_status')}",
            flush=True,
        )
        samples.append(TrajectorySample(row=row, transitions=transitions))
    return samples


def trace_writer(path: Optional[Path]) -> Tuple[Any, Any]:
    if path is None:
        return None, None
    path.parent.mkdir(parents=True, exist_ok=True)
    file = path.open("a", encoding="utf-8")

    def write(obj: Dict[str, Any]) -> None:
        file.write(json_dumps(obj) + "\n")
        file.flush()

    return file, write


def wandb_config(args: argparse.Namespace, *, base_model: str) -> Dict[str, Any]:
    config: Dict[str, Any] = {"base_model": base_model}
    for key, value in vars(args).items():
        if isinstance(value, Path):
            config[key] = str(value)
        elif isinstance(value, (str, int, float, bool)) or value is None:
            config[key] = value
        else:
            config[key] = str(value)
    return config


def init_wandb(args: argparse.Namespace, *, base_model: str) -> Any:
    project = canonical_id(args.wandb_project)
    if not project:
        return None
    try:
        import wandb
    except Exception as exc:
        raise RuntimeError("--wandb-project was set, but wandb could not be imported.") from exc

    kwargs: Dict[str, Any] = {
        "project": project,
        "config": wandb_config(args, base_model=base_model),
    }
    if canonical_id(args.wandb_run_name):
        kwargs["name"] = canonical_id(args.wandb_run_name)
    if canonical_id(args.wandb_entity):
        kwargs["entity"] = canonical_id(args.wandb_entity)
    if canonical_id(args.wandb_mode):
        kwargs["mode"] = canonical_id(args.wandb_mode)
    wandb.init(**kwargs)
    return wandb


def mean_float(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def std_float(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    mean = mean_float(values)
    return float(math.sqrt(sum((value - mean) ** 2 for value in values) / len(values)))


def reward_part_values(samples: Sequence[TrajectorySample], key: str) -> List[float]:
    values: List[float] = []
    for sample in samples:
        value = sample.reward_parts.get(key)
        if isinstance(value, (int, float)):
            values.append(float(value))
    return values


def constraint_values(samples: Sequence[TrajectorySample], key: str) -> List[float]:
    values: List[float] = []
    for sample in samples:
        constraints = sample.reward_parts.get("constraints")
        if not isinstance(constraints, dict):
            continue
        value = constraints.get(key)
        if isinstance(value, (int, float)):
            values.append(float(value))
    return values


def transition_match_values(samples: Sequence[TrajectorySample], key: str) -> List[float]:
    values: List[float] = []
    for sample in samples:
        stats = sample.row.get("transition_match_stats")
        if not isinstance(stats, dict):
            continue
        value = stats.get(key)
        if isinstance(value, (int, float)):
            values.append(float(value))
    return values


def trajectory_seconds_values(samples: Sequence[TrajectorySample]) -> List[float]:
    values: List[float] = []
    for sample in samples:
        value = sample.row.get("trajectory_seconds")
        if isinstance(value, (int, float)):
            values.append(float(value))
    return values


def build_tracking_metrics(
    *,
    samples: Sequence[TrajectorySample],
    best_sample: TrajectorySample,
    update_stats: Dict[str, float],
    committed_memory_count: int,
    new_profile: Optional[str],
) -> Dict[str, float]:
    rewards = [float(sample.reward) for sample in samples]
    advantages = [float(sample.advantage) for sample in samples]
    trajectory_seconds = trajectory_seconds_values(samples)
    metrics: Dict[str, float] = {
        "reward/mean": mean_float(rewards),
        "reward/std": std_float(rewards),
        "reward/min": min(rewards) if rewards else 0.0,
        "reward/max": max(rewards) if rewards else 0.0,
        "reward/best": float(best_sample.reward),
        "advantage/mean": mean_float(advantages),
        "advantage/std": std_float(advantages),
        "update/loss": float(update_stats.get("loss", 0.0)),
        "update/transitions": float(update_stats.get("transitions", 0.0)),
        "update/tokens": float(update_stats.get("tokens", 0.0)),
        "memory/committed": float(committed_memory_count),
        "memory/profile_updated": float(bool(new_profile)),
        "transition_match/trace_id": sum(transition_match_values(samples, "trace_id")),
        "transition_match/raw_output": sum(transition_match_values(samples, "raw_output")),
        "transition_match/missing": sum(transition_match_values(samples, "missing")),
        "time/trajectory_mean_sec": mean_float(trajectory_seconds),
        "time/trajectory_total_sec": sum(trajectory_seconds),
        "time/trajectory_max_sec": max(trajectory_seconds) if trajectory_seconds else 0.0,
    }
    for key in ("coverage", "false_positive", "ask_count", "retrieve_count", "covered_count", "target_count"):
        values = reward_part_values(samples, key)
        metrics[f"reward_parts/{key}_mean"] = mean_float(values)
    for key in ("rep", "multi"):
        values = constraint_values(samples, key)
        metrics[f"constraints/{key}_mean"] = mean_float(values)
    return metrics


def json_compatible_id(value: Any) -> Any:
    text = canonical_id(value)
    if text.isdigit():
        return int(text)
    return text


def append_jsonl(path: Optional[Path], rows: Sequence[Dict[str, Any]]) -> None:
    if path is None or not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        for row in rows:
            file.write(json_dumps(row) + "\n")


def read_jsonl_rows(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL row {path}:{line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"JSONL row must be an object: {path}:{line_number}")
            rows.append(row)
    return rows


def write_jsonl_atomic(path: Optional[Path], rows: Sequence[Dict[str, Any]]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json_dumps(row) + "\n")
    tmp_path.replace(path)


def storage_memory_row(
    row: Dict[str, Any],
    *,
    global_step: int,
    generation_index: Any,
    reward: float,
) -> Dict[str, Any]:
    user_id = canonical_id(row.get("user_id"))
    instance_id = row.get("instance_id")
    slot_id = canonical_id(row.get("slot_id"))
    metadata = {
        "memory_namespace": "online_grpo",
        "user_id": user_id,
        "instance_id": json_compatible_id(instance_id),
        "slot_id": slot_id,
        "source": canonical_id(row.get("source")) or "judge",
        "source_run": "trajectory_grpo_online",
        "run_id": canonical_id(row.get("run_id")),
        "global_step": global_step,
        "generation_index": generation_index,
        "reward": reward,
        "profile_candidate": bool(row.get("profile_candidate")),
        "judge_reason": canonical_id(row.get("judge_reason")),
        "status": "active",
    }
    return {
        "memory_namespace": "online_grpo",
        "memory_id": canonical_id(row.get("memory_id")),
        "text": canonical_id(row.get("text")) or slot_text(row, include_value=True),
        "slot_id": slot_id,
        "slot_name": canonical_id(row.get("slot_name")),
        "purpose": canonical_id(row.get("purpose")),
        "value": canonical_id(row.get("value")),
        "metadata": metadata,
    }


def storage_profile_row(
    *,
    instance: infer.InstanceData,
    profile: str,
    selected_memory_rows: Sequence[Dict[str, Any]],
    memory_debug: Dict[str, Any],
    profile_context: Optional[Dict[str, Any]],
    run_id: str,
    global_step: int,
    generation_index: Any,
    reward: float,
) -> Dict[str, Any]:
    context = profile_context or {}
    supporting_slot_ids = [
        canonical_id(slot_id)
        for slot_id in context.get("supporting_slot_ids", [])
        if canonical_id(slot_id)
    ]
    supporting_slots = [
        copy.deepcopy(slot)
        for slot in context.get("supporting_slots", [])
        if isinstance(slot, dict)
    ]
    supporting_memory_ids = [
        canonical_id(slot.get("memory_id"))
        for slot in supporting_slots
        if canonical_id(slot.get("memory_id"))
    ]
    confidence = canonical_id(context.get("confidence")).casefold() or canonical_id(
        memory_debug.get("profile_confidence")
    ).casefold() or "medium"
    if confidence not in {"high", "medium", "low"}:
        confidence = "medium"
    return {
        "profile_namespace": "online_grpo",
        "profile_id": f"online_grpo:{run_id}:{instance.user_id}:{instance.instance_id}:step_{global_step}",
        "user_id": instance.user_id,
        "instance_id": json_compatible_id(instance.instance_id),
        "profile_memory": profile,
        "supporting_slot_ids": supporting_slot_ids,
        "supporting_memory_ids": supporting_memory_ids,
        "supporting_slots": supporting_slots,
        "confidence": confidence,
        "source": canonical_id(memory_debug.get("mode")) or "judge",
        "source_run": "trajectory_grpo_online",
        "run_id": run_id,
        "global_step": global_step,
        "generation_index": generation_index,
        "reward": reward,
        "status": "active",
    }


class OnlineStatePersistence:
    def __init__(
        self,
        *,
        run_id: str,
        memory_jsonl: Path,
        memory_by_user_dir: Path,
        profile_jsonl: Path,
        profile_latest_jsonl: Path,
    ) -> None:
        self.run_id = run_id
        self.memory_jsonl = memory_jsonl
        self.memory_by_user_dir = memory_by_user_dir
        self.profile_jsonl = profile_jsonl
        self.profile_latest_jsonl = profile_latest_jsonl
        self.latest_profiles_by_user: Dict[str, Dict[str, Any]] = {}
        for row in read_jsonl_rows(profile_latest_jsonl):
            user_id = canonical_id(row.get("user_id"))
            if user_id:
                self.latest_profiles_by_user[user_id] = row

    def save_update(
        self,
        *,
        instance: infer.InstanceData,
        global_step: int,
        best_sample: TrajectorySample,
        committed_memory_rows: Sequence[Dict[str, Any]],
        selected_memory_rows: Sequence[Dict[str, Any]],
        new_profile: Optional[str],
        new_profile_context: Optional[Dict[str, Any]],
        memory_debug: Dict[str, Any],
    ) -> Dict[str, Any]:
        generation_index = best_sample.row.get("generation_index")
        reward = float(best_sample.reward)
        storage_rows = [
            storage_memory_row(
                row,
                global_step=global_step,
                generation_index=generation_index,
                reward=reward,
            )
            for row in committed_memory_rows
        ]
        append_jsonl(self.memory_jsonl, storage_rows)

        by_user_counts: Dict[str, int] = {}
        rows_by_user: Dict[str, List[Dict[str, Any]]] = {}
        for row in storage_rows:
            metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
            user_id = canonical_id(metadata.get("user_id"))
            if not user_id:
                continue
            rows_by_user.setdefault(user_id, []).append(row)
        for user_id, rows in rows_by_user.items():
            shard_path = self.memory_by_user_dir / f"{infer.safe_user_filename(user_id)}.jsonl"
            append_jsonl(shard_path, rows)
            by_user_counts[user_id] = len(rows)

        profile_saved = False
        if new_profile:
            profile_row = storage_profile_row(
                instance=instance,
                profile=new_profile,
                selected_memory_rows=selected_memory_rows,
                memory_debug=memory_debug,
                profile_context=new_profile_context,
                run_id=self.run_id,
                global_step=global_step,
                generation_index=generation_index,
                reward=reward,
            )
            append_jsonl(self.profile_jsonl, [profile_row])
            self.latest_profiles_by_user[instance.user_id] = profile_row
            latest_rows = sorted(
                self.latest_profiles_by_user.values(),
                key=lambda row: value_sort_key(canonical_id(row.get("user_id"))),
            )
            write_jsonl_atomic(self.profile_latest_jsonl, latest_rows)
            profile_saved = True

        return {
            "memory_jsonl": str(self.memory_jsonl),
            "memory_by_user_dir": str(self.memory_by_user_dir),
            "memory_rows_saved": len(storage_rows),
            "memory_rows_saved_by_user": by_user_counts,
            "profile_jsonl": str(self.profile_jsonl),
            "profile_latest_jsonl": str(self.profile_latest_jsonl),
            "profile_saved": profile_saved,
        }


def build_online_state_persistence(args: argparse.Namespace) -> OnlineStatePersistence:
    online_state_dir = args.online_state_dir or DEFAULT_ONLINE_STATE_ROOT / args.online_run_id
    return OnlineStatePersistence(
        run_id=args.online_run_id,
        memory_jsonl=args.online_memory_jsonl or online_state_dir / "memory" / "online_memory.jsonl",
        memory_by_user_dir=args.online_memory_by_user_dir or online_state_dir / "memory" / "by_user",
        profile_jsonl=args.online_profile_jsonl or online_state_dir / "profiles" / "online_profiles.jsonl",
        profile_latest_jsonl=args.online_profile_latest_jsonl
        or online_state_dir / "profiles" / "online_profiles_latest.jsonl",
    )


def row_global_step(row: Dict[str, Any]) -> Optional[int]:
    candidates = [row.get("global_step"), row.get("step")]
    metadata = row.get("metadata")
    if isinstance(metadata, dict):
        candidates.append(metadata.get("global_step"))
    for value in candidates:
        text = canonical_id(value)
        if text.isdigit():
            return int(text)
    return None


def storage_row_to_memory_row(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    user_id = canonical_id(metadata.get("user_id"))
    memory_id = canonical_id(row.get("memory_id"))
    if not user_id or not memory_id:
        return None
    return {
        "memory_id": memory_id,
        "user_id": user_id,
        "instance_id": metadata.get("instance_id"),
        "slot_id": canonical_id(metadata.get("slot_id")) or canonical_id(row.get("slot_id")),
        "slot_name": canonical_id(row.get("slot_name")),
        "purpose": canonical_id(row.get("purpose")),
        "value": canonical_id(row.get("value")),
        "source": canonical_id(metadata.get("source")) or "judge",
        "run_id": canonical_id(metadata.get("run_id")),
        "global_step": row_global_step(row),
        "generation_index": metadata.get("generation_index"),
        "profile_candidate": bool(metadata.get("profile_candidate")),
        "judge_reason": canonical_id(metadata.get("judge_reason")),
        "text": canonical_id(row.get("text")),
    }


def rebuild_memory_by_user_shards(online_state: OnlineStatePersistence, rows: Sequence[Dict[str, Any]]) -> None:
    online_state.memory_by_user_dir.mkdir(parents=True, exist_ok=True)
    for shard_path in online_state.memory_by_user_dir.glob("*.jsonl"):
        shard_path.unlink()

    rows_by_user: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        user_id = canonical_id(metadata.get("user_id"))
        if user_id:
            rows_by_user.setdefault(user_id, []).append(row)
    for user_id, user_rows in rows_by_user.items():
        shard_path = online_state.memory_by_user_dir / f"{infer.safe_user_filename(user_id)}.jsonl"
        write_jsonl_atomic(shard_path, user_rows)


def latest_profiles_by_user(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    latest: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        user_id = canonical_id(row.get("user_id"))
        if not user_id:
            continue
        previous = latest.get(user_id)
        if previous is None or (row_global_step(row) or 0) >= (row_global_step(previous) or 0):
            latest[user_id] = row
    return latest


def prune_trace_to_step(path: Optional[Path], max_global_step: int) -> None:
    if path is None or not path.exists():
        return
    rows = read_jsonl_rows(path)
    kept = [
        row
        for row in rows
        if (row_global_step(row) is None or (row_global_step(row) or 0) <= max_global_step)
    ]
    if len(kept) != len(rows):
        write_jsonl_atomic(path, kept)
        print(
            f"pruned trace rows after step {max_global_step}: {len(rows) - len(kept)} removed",
            flush=True,
        )


def restore_online_state_for_resume(
    *,
    memory_store: OnlineMemoryStore,
    online_state: OnlineStatePersistence,
    max_global_step: int,
) -> None:
    memory_rows = read_jsonl_rows(online_state.memory_jsonl)
    kept_memory_rows = [
        row
        for row in memory_rows
        if (row_global_step(row) is None or (row_global_step(row) or 0) <= max_global_step)
    ]
    if len(kept_memory_rows) != len(memory_rows):
        write_jsonl_atomic(online_state.memory_jsonl, kept_memory_rows)
    rebuild_memory_by_user_shards(online_state, kept_memory_rows)

    internal_rows = [
        converted
        for row in kept_memory_rows
        for converted in [storage_row_to_memory_row(row)]
        if converted is not None
    ]
    committed_rows = memory_store.add_memories(internal_rows)

    profile_rows = read_jsonl_rows(online_state.profile_jsonl)
    kept_profile_rows = [
        row
        for row in profile_rows
        if (row_global_step(row) is None or (row_global_step(row) or 0) <= max_global_step)
    ]
    if len(kept_profile_rows) != len(profile_rows):
        write_jsonl_atomic(online_state.profile_jsonl, kept_profile_rows)
    latest_profiles = latest_profiles_by_user(kept_profile_rows)
    online_state.latest_profiles_by_user = latest_profiles
    write_jsonl_atomic(
        online_state.profile_latest_jsonl,
        sorted(latest_profiles.values(), key=lambda row: value_sort_key(canonical_id(row.get("user_id")))),
    )
    for row in latest_profiles.values():
        user_id = canonical_id(row.get("user_id"))
        profile = canonical_id(row.get("profile_memory"))
        if not user_id or not profile:
            continue
        memory_store.set_profile(
            user_id,
            profile,
            profile_context={
                "profile_memory": profile,
                "supporting_slot_ids": [
                    canonical_id(value)
                    for value in row.get("supporting_slot_ids", [])
                    if canonical_id(value)
                ],
                "supporting_slots": [
                    copy.deepcopy(slot)
                    for slot in row.get("supporting_slots", [])
                    if isinstance(slot, dict)
                ],
                "confidence": canonical_id(row.get("confidence")).casefold() or "low",
            },
        )

    print(
        f"restored online state through step {max_global_step}: "
        f"memories={len(committed_rows)} "
        f"profiles={len(latest_profiles)} "
        f"pruned_memories={len(memory_rows) - len(kept_memory_rows)} "
        f"pruned_profiles={len(profile_rows) - len(kept_profile_rows)}",
        flush=True,
    )


def main() -> None:
    args = parse_args()
    args.online_run_id = canonical_id(args.online_run_id) or time.strftime(
        "%Y%m%dT%H%M%SZ",
        time.gmtime(),
    )
    random.seed(args.seed)
    args.model_root.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(args.model_root))
    os.environ.setdefault("HF_HUB_CACHE", str(args.model_root / "hub"))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(args.model_root))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    instances = load_instances_for_training(args)
    target_sets = load_target_sets(args.target_dir)
    personas = infer.load_personas(args.persona_file)
    agent_template = args.agent_prompt.read_text(encoding="utf-8")
    user_template = args.user_sim_prompt.read_text(encoding="utf-8")

    print(f"instances={len(instances)} split={args.split}", flush=True)
    if args.init_lora:
        print(f"adapter_model=<fresh LoRA on {args.base_model or 'Qwen/Qwen3-8B'}>", flush=True)
    else:
        print(f"adapter_model={args.adapter_model}", flush=True)
    if args.dry_run:
        print("dry_run_ok", flush=True)
        return

    try:
        import torch
    except ImportError as exc:
        raise ImportError("Trajectory GRPO requires torch.") from exc

    resume_checkpoint: Optional[str] = None
    if args.resume_from_checkpoint:
        resume_checkpoint = resolve_resume_checkpoint(args.resume_from_checkpoint, args.output_dir)
        if resume_checkpoint:
            print(f"resume_checkpoint={resume_checkpoint}", flush=True)
            args.adapter_model = Path(resume_checkpoint)
            args.init_lora = False

    torch.manual_seed(args.seed)
    model, tokenizer, base_model = build_model_and_tokenizer(args)
    print(f"base_model={base_model}", flush=True)

    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    resume_global_step = 0
    resume_instance_cursor = 0
    resume_state: Dict[str, Any] = {}
    if resume_checkpoint:
        resume_global_step, resume_instance_cursor, resume_state = load_resume_training_state(
            checkpoint_dir=Path(resume_checkpoint),
            optimizer=optimizer,
        )
        resume_online_run_id = canonical_id(resume_state.get("online_run_id"))
        if resume_online_run_id and args.online_run_id != resume_online_run_id:
            print(
                f"resume overriding online_run_id {args.online_run_id} -> {resume_online_run_id}",
                flush=True,
            )
            args.online_run_id = resume_online_run_id
        resume_online_state_dir = canonical_id(resume_state.get("online_state_dir"))
        if resume_online_state_dir:
            if args.online_state_dir != Path(resume_online_state_dir):
                print(
                    f"resume overriding online_state_dir {args.online_state_dir} -> "
                    f"{resume_online_state_dir}",
                    flush=True,
                )
            args.online_state_dir = Path(resume_online_state_dir)
        print(
            f"resume_state global_step={resume_global_step} "
            f"instance_cursor={resume_instance_cursor}",
            flush=True,
        )
    wandb_backend = init_wandb(args, base_model=base_model)
    policy_backend = PolicyBackend(
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=args.agent_max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )
    user_backend = build_user_backend(args)
    embedder = TextEmbeddingModel(
        model_name=args.reward_embed_model,
        cache_dir=args.model_root,
        device=args.reward_embed_device,
        batch_size=args.embedding_batch_size,
    )
    memory_store = OnlineMemoryStore(
        embedder=embedder,
        top_k=args.online_memory_top_k,
        search_k=args.online_memory_search_k,
        exclude_same_instance=not args.include_same_instance_memory,
    )
    memory_updater = build_memory_updater(args)
    online_state = build_online_state_persistence(args)
    if resume_checkpoint:
        restore_online_state_for_resume(
            memory_store=memory_store,
            online_state=online_state,
            max_global_step=resume_global_step,
        )
        prune_trace_to_step(args.trace_jsonl, resume_global_step)
    trace_file, write_trace = trace_writer(args.trace_jsonl)
    print(
        "online_state_outputs="
        f"run_id:{online_state.run_id} "
        f"memory_jsonl:{online_state.memory_jsonl} "
        f"memory_by_user_dir:{online_state.memory_by_user_dir} "
        f"profile_jsonl:{online_state.profile_jsonl} "
        f"profile_latest_jsonl:{online_state.profile_latest_jsonl}",
        flush=True,
    )

    try:
        global_step = resume_global_step
        instance_cursor = resume_instance_cursor
        while global_step < args.max_steps:
            instance = instances[instance_cursor % len(instances)]
            instance_cursor += 1
            persona = personas.get(instance.instance_id, NO_VALUE_PROFILE) or NO_VALUE_PROFILE
            targets = target_sets.get(instance.instance_id, [])
            if not targets:
                print(f"skip instance_id={instance.instance_id}: no KEEP targets", flush=True)
                continue

            memory_snapshot = memory_store.snapshot()
            print(
                f"[step {global_step + 1}/{args.max_steps}] "
                f"instance_id={instance.instance_id} user_id={instance.user_id} "
                f"profile={infer.clip(memory_snapshot.profile_for_user(instance.user_id), 120)}",
                flush=True,
            )
            samples = rollout_group(
                instance=instance,
                persona=persona,
                policy_backend=policy_backend,
                user_backend=user_backend,
                memory_snapshot=memory_snapshot,
                agent_template=agent_template,
                user_template=user_template,
                args=args,
            )
            for sample in samples:
                sample.reward, sample.reward_parts = trajectory_reward(
                    row=sample.row,
                    targets=targets,
                    embedder=embedder,
                    args=args,
                )
            compute_advantages(samples)
            update_stats = grpo_update(
                model=model,
                optimizer=optimizer,
                samples=samples,
                clip_eps=args.clip_eps,
                grad_clip=args.grad_clip,
            )

            best_sample = max(samples, key=lambda sample: sample.reward)
            next_global_step = global_step + 1
            current_profile_context = memory_store.profile_context_for_user(instance.user_id)
            new_memories, new_profile, memory_debug = memory_updater.update(
                instance=instance,
                trajectory=best_sample.row,
                current_profile=memory_store.profile_for_user(instance.user_id),
                current_profile_context=current_profile_context,
                global_step=next_global_step,
                generation_index=best_sample.row.get("generation_index"),
                run_id=args.online_run_id,
            )
            committed_memories = memory_store.add_memories(new_memories)
            committed_memory_count = len(committed_memories)
            new_profile_context = None
            if new_profile:
                new_profile_context = build_profile_context_from_update(
                    instance=instance,
                    profile=new_profile,
                    selected_memory_rows=new_memories,
                    memory_debug=memory_debug,
                    current_profile_context=current_profile_context,
                )
                memory_store.set_profile(
                    instance.user_id,
                    new_profile,
                    profile_context=new_profile_context,
                )
            online_state_stats = online_state.save_update(
                instance=instance,
                global_step=next_global_step,
                best_sample=best_sample,
                committed_memory_rows=committed_memories,
                selected_memory_rows=new_memories,
                new_profile=new_profile,
                new_profile_context=new_profile_context,
                memory_debug=memory_debug,
            )

            global_step = next_global_step
            rewards = [sample.reward for sample in samples]
            tracking_metrics = build_tracking_metrics(
                samples=samples,
                best_sample=best_sample,
                update_stats=update_stats,
                committed_memory_count=committed_memory_count,
                new_profile=new_profile,
            )
            if global_step % args.logging_steps == 0:
                print(
                    f"  rewards={','.join(f'{reward:.4f}' for reward in rewards)} "
                    f"std={tracking_metrics['reward/std']:.4f} "
                    f"best={best_sample.reward:.4f} "
                    f"loss={update_stats['loss']:.6f} "
                    f"transitions={int(update_stats['transitions'])} "
                    f"commit_mem={committed_memory_count} "
                    f"profile_updated={bool(new_profile)}",
                    flush=True,
                )
            if write_trace:
                write_trace(
                    {
                        "step": global_step,
                        "instance_id": instance.instance_id,
                        "user_id": instance.user_id,
                        "rewards": rewards,
                        "advantages": [sample.advantage for sample in samples],
                        "trajectory_seconds": [
                            sample.row.get("trajectory_seconds") for sample in samples
                        ],
                        "reward_parts": [sample.reward_parts for sample in samples],
                        "best_generation_index": best_sample.row.get("generation_index"),
                        "update_stats": update_stats,
                        "tracking_metrics": tracking_metrics,
                        "memory_debug": memory_debug,
                        "online_state": online_state_stats,
                    }
                )
            if wandb_backend is not None:
                wandb_backend.log(tracking_metrics, step=global_step)
            if args.save_steps > 0 and global_step % args.save_steps == 0:
                save_checkpoint(
                    model,
                    tokenizer,
                    args.output_dir,
                    global_step,
                    optimizer=optimizer,
                    instance_cursor=instance_cursor,
                    online_run_id=args.online_run_id,
                    online_state_dir=online_state.memory_jsonl.parent.parent,
                )

        model.save_pretrained(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)
        print(f"saved final adapter to {args.output_dir}", flush=True)
    finally:
        if trace_file is not None:
            trace_file.close()
        if wandb_backend is not None:
            wandb_backend.finish()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        raise
