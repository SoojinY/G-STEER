#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import copy
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from jinja2 import Template

from utils import common
from utils.paths import package_root


PROJECT_ROOT = package_root()
BALANCED_DIR = PROJECT_ROOT / "balanced"
DEFAULT_TARGET_DIR = PROJECT_ROOT / "data/elicitation_targets_valid"
DEFAULT_PERSONA_FILE = PROJECT_ROOT / "data/user_persona_per_instance.jsonl"
DEFAULT_PROFILE_FILE = (
    PROJECT_ROOT / "data/offline_target_renderings/offline_user_memory_by_instance_gpt54.jsonl"
)
DEFAULT_TEST_SPLIT = PROJECT_ROOT / "splits/test_split_id_balanced.csv"
DEFAULT_AGENT_PROMPT = PROJECT_ROOT / "prompts/4_agent.jinja2"
DEFAULT_USER_SIM_PROMPT = PROJECT_ROOT / "prompts/5-2_user_simulator.jinja2"
DEFAULT_FAISS_DIR = BALANCED_DIR / "offline_sft_slot_memory/faiss_by_user"
DEFAULT_MODEL_CACHE_DIR = PROJECT_ROOT / "models"
NO_VALUE_PROFILE = "NO_VALUE"
NO_USER_MEMORY = "NO USER MEMORY"

canonical_id = common.canonical_id
input_sort_key = common.input_sort_key
read_json = common.read_json
read_jsonl = common.read_jsonl
requested_ids = common.requested_values
safe_user_filename = common.safe_user_filename
value_sort_key = common.value_sort_key


class InvalidAgentOutput(ValueError):
    pass


@dataclass
class InstanceData:
    instance_id: str
    raw_instance_id: Any
    task_id: Any
    task: str
    user_id: str
    user_sim_targets: List[Dict[str, str]]


@dataclass
class AgentStep:
    reasoning: str
    covered_slot_ids: List[str]
    covered_slot_text: str
    newly_activated_specs: List[Tuple[str, str]]
    newly_activated_text: str
    execute_type: str
    target_slot_ids: List[str]
    action: str
    raw_output: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run interactive agent/user-simulator inference rollouts.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--target-dir", type=Path, default=DEFAULT_TARGET_DIR)
    parser.add_argument("--persona-file", type=Path, default=DEFAULT_PERSONA_FILE)
    parser.add_argument("--profile-file", type=Path, default=DEFAULT_PROFILE_FILE)
    parser.add_argument("--profile-seed", type=int, default=42)
    parser.add_argument("--agent-prompt", type=Path, default=DEFAULT_AGENT_PROMPT)
    parser.add_argument("--user-sim-prompt", type=Path, default=DEFAULT_USER_SIM_PROMPT)

    parser.add_argument("--agent-model", default="Qwen/Qwen3-8B")
    parser.add_argument("--agent-adapter", default=None)
    parser.add_argument("--agent-gpus", type=int, default=None)
    parser.add_argument("--agent-device-map", default="auto")
    parser.add_argument("--agent-max-new-tokens", type=int, default=1024)
    parser.add_argument("--agent-temperature", type=float, default=0.0)
    parser.add_argument("--agent-top-p", type=float, default=1.0)

    parser.add_argument("--user-sim-base-url", default=None)
    parser.add_argument("--user-sim-model", default="Qwen/Qwen3-32B")
    parser.add_argument("--user-sim-api-key", default="EMPTY")
    parser.add_argument("--user-sim-timeout", type=float, default=300.0)
    parser.add_argument("--user-sim-max-tokens", type=int, default=768)
    parser.add_argument("--user-sim-temperature", type=float, default=0.2)
    parser.add_argument("--user-sim-top-p", type=float, default=1.0)

    parser.add_argument("--faiss-dir", type=Path, default=DEFAULT_FAISS_DIR)
    parser.add_argument("--faiss-model-cache-dir", type=Path, default=DEFAULT_MODEL_CACHE_DIR)
    parser.add_argument("--faiss-device", default=None)
    parser.add_argument("--faiss-top-k", type=int, default=3)
    parser.add_argument("--faiss-search-k", type=int, default=15)
    parser.add_argument(
        "--include-same-instance-memory",
        action="store_true",
        help="Do not filter FAISS memories from the same instance.",
    )

    parser.add_argument("--instance-id", action="append", default=[])
    parser.add_argument("--instance-ids", default="")
    parser.add_argument(
        "--split",
        action="append",
        default=[],
        help="Comma-separated split names to run. test is the combined heldout set; heldout/eval/all are accepted aliases.",
    )
    parser.add_argument("--test-split", type=Path, default=DEFAULT_TEST_SPLIT)
    parser.add_argument("--sample-k", type=int, default=-1)
    parser.add_argument("--max-step-index", type=int, default=30)
    parser.add_argument("--max-agent-retries", type=int, default=5)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--mock-backends", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--append", action="store_true")
    return parser.parse_args()


def maybe_int(value: Any) -> Any:
    text = canonical_id(value)
    if text.isdigit():
        return int(text)
    return value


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


def requested_instance_ids(args: argparse.Namespace) -> set[str]:
    requested = requested_ids(args.instance_ids, args.instance_id)
    split_names: set[str] = set()
    for raw_split in args.split:
        for split_name in str(raw_split).split(","):
            split_name = split_name.strip().casefold()
            if split_name:
                split_names.add(split_name)

    if not split_names:
        return requested

    test_names = {"test", "heldout", "eval", "evaluation", "all"}
    allowed = test_names
    unknown = split_names - allowed
    if unknown:
        raise ValueError(
            f"Unsupported split name(s): {', '.join(sorted(unknown))}. "
            "Use test; heldout/eval/all are aliases for the same combined test set."
        )

    split_ids: set[str] = set()
    if split_names & test_names:
        split_ids.update(read_split_ids(args.test_split))
    return requested | split_ids


def json_dumps(obj: Any, *, indent: Optional[int] = None) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=indent)


def clip(text: Any, n: int = 500) -> str:
    value = canonical_id(text)
    return value if len(value) <= n else value[:n] + " ..."


def strip_thinking_text(text: str) -> str:
    value = text.strip()
    if not value:
        return value
    lower = value.lower()
    close_tag = "</think>"
    close_index = lower.rfind(close_tag)
    if close_index >= 0:
        value = value[close_index + len(close_tag) :].strip()
    value = re.sub(r"<think\b[^>]*>.*?</think>", "", value, flags=re.IGNORECASE | re.DOTALL).strip()
    if re.match(r"^<think\b", value, flags=re.IGNORECASE):
        return ""
    return value


def import_required(module_name: str, install_hint: str) -> Any:
    try:
        return __import__(module_name)
    except Exception as exc:
        raise RuntimeError(
            f"Missing dependency {module_name!r}. Install it first, for example:\n"
            f"  {install_hint}"
        ) from exc


def selected_target_paths(target_dir: Path, requested: set[str], sample_k: int) -> List[Path]:
    if not target_dir.exists():
        raise FileNotFoundError(f"Target directory does not exist: {target_dir}")
    paths = [
        path
        for path in target_dir.glob("*.json")
        if path.is_file()
        and not path.name.startswith("_")
        and (not requested or path.stem in requested)
    ]
    paths = sorted(paths, key=input_sort_key)
    if sample_k >= 0:
        paths = paths[:sample_k]
    if not paths:
        raise ValueError(f"No target files selected from {target_dir}")
    return paths


def load_instances(target_dir: Path, requested: set[str], sample_k: int) -> List[InstanceData]:
    instances: List[InstanceData] = []
    for path in selected_target_paths(target_dir, requested, sample_k):
        obj = read_json(path)
        instance_id = canonical_id(obj.get("instance_id", path.stem))
        task = canonical_id(obj.get("task"))
        user_id = canonical_id(obj.get("user_id"))
        if not instance_id or not task or not user_id:
            raise ValueError(f"Target file missing instance_id/task/user_id: {path}")

        user_sim_targets: List[Dict[str, str]] = []
        targets = obj.get("elicitation_targets")
        if not isinstance(targets, list):
            raise ValueError(f"Target file missing elicitation_targets list: {path}")
        for target in targets:
            if not isinstance(target, dict):
                continue
            validation = target.get("validation")
            decision = validation.get("decision") if isinstance(validation, dict) else None
            if decision != "KEEP":
                continue
            compact = {
                "elicitation_target": canonical_id(target.get("elicitation_target")),
                "question_seed": canonical_id(target.get("question_seed")),
                "answer_seed": canonical_id(target.get("answer_seed")),
            }
            if all(compact.values()):
                user_sim_targets.append(compact)
        instances.append(
            InstanceData(
                instance_id=instance_id,
                raw_instance_id=obj.get("instance_id", maybe_int(instance_id)),
                task_id=obj.get("task_id"),
                task=task,
                user_id=user_id,
                user_sim_targets=user_sim_targets,
            )
        )
    return instances


def load_profiles(path: Path) -> Dict[str, str]:
    profiles: Dict[str, str] = {}
    if not path.exists():
        return profiles
    for _, row in read_jsonl(path):
        instance_id = canonical_id(row.get("instance_id"))
        profile = row.get("profile_memory")
        if not instance_id:
            continue
        if isinstance(profile, str) and profile.strip():
            profiles[instance_id] = profile.strip()
    return profiles


def load_profiles_by_user(path: Path) -> Dict[str, List[Dict[str, str]]]:
    profiles_by_user: Dict[str, List[Dict[str, str]]] = {}
    if not path.exists():
        return profiles_by_user
    for _, row in read_jsonl(path):
        user_id = canonical_id(row.get("user_id"))
        instance_id = canonical_id(row.get("instance_id"))
        profile = row.get("profile_memory")
        if not user_id or not instance_id:
            continue
        if not isinstance(profile, str) or not profile.strip() or profile.strip() == NO_VALUE_PROFILE:
            continue
        profiles_by_user.setdefault(user_id, []).append(
            {
                "instance_id": instance_id,
                "profile_memory": profile.strip(),
            }
        )
    for rows in profiles_by_user.values():
        rows.sort(key=lambda row: value_sort_key(row["instance_id"]))
    return profiles_by_user


def choose_profile_for_instance(
    *,
    instance: InstanceData,
    profiles_by_instance: Dict[str, str],
    profiles_by_user: Dict[str, List[Dict[str, str]]],
    seed: int,
) -> Tuple[str, Optional[str]]:
    direct_profile = profiles_by_instance.get(instance.instance_id)
    if isinstance(direct_profile, str) and direct_profile.strip():
        return direct_profile.strip(), instance.instance_id

    candidates = profiles_by_user.get(instance.user_id, [])
    if not candidates:
        return NO_VALUE_PROFILE, None

    key = f"{seed}:{instance.instance_id}:{instance.user_id}".encode("utf-8")
    stable_seed = int(hashlib.sha256(key).hexdigest()[:16], 16)
    chosen = random.Random(stable_seed).choice(candidates)
    return chosen["profile_memory"], chosen["instance_id"]


def load_personas(path: Path) -> Dict[str, str]:
    personas: Dict[str, str] = {}
    if not path.exists():
        return personas
    for _, row in read_jsonl(path):
        instance_id = canonical_id(row.get("instance_id"))
        if not instance_id:
            continue
        facts = row.get("relevant_facts")
        if isinstance(facts, list):
            clean = [canonical_id(fact) for fact in facts if canonical_id(fact)]
            if clean:
                personas[instance_id] = "\n".join(f"- {fact}" for fact in clean)
                continue
        summary = canonical_id(row.get("persona_summary"))
        personas[instance_id] = f"- {summary}" if summary else NO_VALUE_PROFILE
    return personas


def dialogue_for_prompt(dialogue_history: Sequence[Dict[str, str]]) -> str:
    if not dialogue_history:
        return "NONE"
    lines: List[str] = []
    turn = dialogue_history[-1]
    slot_id = canonical_id(turn.get("slot_id"))
    question = canonical_id(turn.get("question") or turn.get("agent"))
    answer = canonical_id(turn.get("answer") or turn.get("user"))
    question_label = f"{slot_id} question" if slot_id else "question"
    if question:
        lines.append(f"{question_label}: {question}")
    if answer:
        lines.append(f"answer: {answer}")
    return "\n".join(lines) if lines else "NONE"


def active_slots_json(active_slots: Sequence[Dict[str, Any]]) -> str:
    return json_dumps(list(active_slots), indent=2)


def configure_visible_devices(agent_gpus: Optional[int]) -> None:
    if agent_gpus is None or agent_gpus <= 0:
        return
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        devices = [device.strip() for device in visible.split(",") if device.strip()]
        if len(devices) > agent_gpus:
            os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(devices[:agent_gpus])
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(index) for index in range(agent_gpus))


class LocalCausalLMBackend:
    def __init__(
        self,
        *,
        model_name_or_path: str,
        adapter_path: Optional[str],
        cache_dir: Path,
        device_map: Optional[str],
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        agent_gpus: Optional[int],
    ) -> None:
        configure_visible_devices(agent_gpus)
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError("Local agent backend requires torch and transformers.") from exc

        self.torch = torch
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p

        resolved_model = model_name_or_path
        resolved_adapter = adapter_path
        if resolved_adapter is None:
            adapter_config_path = Path(model_name_or_path) / "adapter_config.json"
            if adapter_config_path.exists():
                config = read_json(adapter_config_path)
                base_model = canonical_id(config.get("base_model_name_or_path"))
                if not base_model:
                    raise ValueError(f"Adapter config missing base model: {adapter_config_path}")
                resolved_model = base_model
                resolved_adapter = model_name_or_path

        tokenizer_kwargs: Dict[str, Any] = {
            "cache_dir": str(cache_dir),
            "trust_remote_code": True,
        }
        model_kwargs: Dict[str, Any] = {
            "cache_dir": str(cache_dir),
            "trust_remote_code": True,
            "torch_dtype": "auto",
        }
        if device_map:
            model_kwargs["device_map"] = device_map

        self.tokenizer = AutoTokenizer.from_pretrained(resolved_model, **tokenizer_kwargs)
        self.model = AutoModelForCausalLM.from_pretrained(resolved_model, **model_kwargs)
        if resolved_adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, resolved_adapter)
        self.model.eval()
        if self.temperature <= 0:
            # Qwen generation_config may ship with sampling defaults such as
            # temperature=0.6 and top_k=20. Clear them for greedy decoding so
            # transformers does not warn on every generation call.
            self.model.generation_config.do_sample = False
            self.model.generation_config.temperature = None
            self.model.generation_config.top_p = 1.0
            self.model.generation_config.top_k = 50

    def generate(self, prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        chat_kwargs: Dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        try:
            prompt_text = self.tokenizer.apply_chat_template(
                messages,
                enable_thinking=False,
                **chat_kwargs,
            )
        except TypeError:
            prompt_text = self.tokenizer.apply_chat_template(messages, **chat_kwargs)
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
        else:
            gen_kwargs["temperature"] = None
            gen_kwargs["top_k"] = 50
            gen_kwargs["top_p"] = 1.0
        with self.torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)
        input_len = inputs["input_ids"].shape[-1]
        return self.tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True).strip()


class OpenAIChatBackend:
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

    def post_chat_completion(self, payload: Dict[str, Any]) -> Dict[str, Any]:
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
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"User simulator HTTP error {exc.code}: {detail}") from exc

    def generate(self, prompt: str) -> str:
        user_content = (
            f"{prompt.rstrip()}\n\n"
            "Return only the final simulated user response. "
            "Do not include reasoning, analysis, or <think> tags.\n\n"
            "/no_think"
        )
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "Return only the simulated user's final answer. Do not reveal reasoning.",
                },
                {"role": "user", "content": user_content},
            ],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        try:
            data = self.post_chat_completion(payload)
        except RuntimeError as exc:
            if "chat_template_kwargs" not in str(exc):
                raise
            payload.pop("chat_template_kwargs", None)
            data = self.post_chat_completion(payload)
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise RuntimeError(f"OpenAI-compatible response has no choices: {data}")
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError(f"OpenAI-compatible response has no message content: {data}")
        cleaned = strip_thinking_text(content)
        if not cleaned:
            raise RuntimeError(
                "User simulator returned only Qwen thinking text without a final answer. "
                "Restart the inference job with a higher --user-sim-max-tokens value, "
                "or confirm the vLLM server accepts chat_template_kwargs.enable_thinking=false."
            )
        return cleaned


class MockAgentBackend:
    def generate(self, prompt: str) -> str:
        step_match = re.search(r"Step index:\s*(\d+)", prompt)
        step_index = int(step_match.group(1)) if step_match else 0
        if step_index == 0:
            return "\n".join(
                [
                    "[PLAN]",
                    "reasoning: I need one task-specific preference before asking the user.",
                    "",
                    "covered_slot_ids: NONE",
                    "",
                    "newly_activated_slots: primary preference | Clarify the main user-specific preference.",
                    "",
                    "[EXECUTE]",
                    "type: RETRIEVE",
                    "",
                    "target_slot_ids: s_01",
                    "",
                    "action: primary preference: user preference for the task",
                ]
            )
        if step_index == 1:
            return "\n".join(
                [
                    "[PLAN]",
                    "reasoning: Memory did not fully resolve the preference, so I should ask once.",
                    "",
                    "covered_slot_ids: NONE",
                    "",
                    "newly_activated_slots: NONE",
                    "",
                    "[EXECUTE]",
                    "type: ASK",
                    "",
                    "target_slot_ids: s_01",
                    "",
                    "action: What preference should I prioritize for this research?",
                ]
            )
        return "\n".join(
            [
                "[PLAN]",
                "reasoning: The user answer is enough to produce a refined request.",
                "",
                "covered_slot_ids: s_01",
                "",
                "newly_activated_slots: NONE",
                "",
                "[EXECUTE]",
                "type: STOP",
                "",
                "target_slot_ids: NONE",
                "",
                "action: Produce the research request using the clarified preference.",
            ]
        )


class MockUserBackend:
    def generate(self, prompt: str) -> str:
        return "I would prioritize practicality and concrete recommendations."


class FaissMemorySearcher:
    def __init__(
        self,
        *,
        faiss_dir: Path,
        model_cache_dir: Path,
        device: Optional[str],
        search_k: int,
        top_k: int,
        exclude_same_instance: bool,
    ) -> None:
        self.faiss_dir = faiss_dir
        self.search_k = search_k
        self.top_k = top_k
        self.exclude_same_instance = exclude_same_instance
        self.faiss = import_required("faiss", "pip install faiss-cpu")
        self.numpy = import_required("numpy", "pip install numpy")
        sentence_transformers = import_required(
            "sentence_transformers",
            "pip install sentence-transformers",
        )

        manifest_path = faiss_dir / "faiss_manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Missing FAISS manifest: {manifest_path}")
        self.manifest = read_json(manifest_path)
        self.metric = canonical_id(self.manifest.get("metric")) or "cosine"
        self.model_name = (
            canonical_id(self.manifest.get("model")) or "sentence-transformers/all-mpnet-base-v2"
        )
        model_cache_dir.mkdir(parents=True, exist_ok=True)
        kwargs: Dict[str, Any] = {}
        if device:
            kwargs["device"] = device
        self.model = sentence_transformers.SentenceTransformer(
            self.model_name,
            cache_folder=str(model_cache_dir),
            **kwargs,
        )
        self.index_cache: Dict[str, Any] = {}
        self.meta_cache: Dict[str, List[Dict[str, Any]]] = {}
        self.raw_search_cache: Dict[Tuple[str, str], List[Tuple[float, Dict[str, Any]]]] = {}

    def has_user(self, user_id: str) -> bool:
        filename = safe_user_filename(user_id)
        return (self.faiss_dir / f"{filename}.faiss").exists() and (
            self.faiss_dir / f"{filename}.meta.jsonl"
        ).exists()

    def load_user(self, user_id: str) -> bool:
        if user_id in self.index_cache:
            return True
        if not self.has_user(user_id):
            return False
        filename = safe_user_filename(user_id)
        self.index_cache[user_id] = self.faiss.read_index(str(self.faiss_dir / f"{filename}.faiss"))
        self.meta_cache[user_id] = [
            row for _, row in read_jsonl(self.faiss_dir / f"{filename}.meta.jsonl")
        ]
        return True

    def search(
        self,
        *,
        user_id: str,
        instance_id: str,
        query: str,
    ) -> List[Dict[str, Any]]:
        if not self.load_user(user_id):
            return []
        cache_key = (user_id, query)
        if cache_key not in self.raw_search_cache:
            index = self.index_cache[user_id]
            meta_rows = self.meta_cache[user_id]
            vector = self.model.encode([query], convert_to_numpy=True)
            vector = self.numpy.asarray(vector, dtype="float32")
            if self.metric == "cosine":
                self.faiss.normalize_L2(vector)
            scores, indices = index.search(vector, min(self.search_k, index.ntotal))
            raw_results: List[Tuple[float, Dict[str, Any]]] = []
            for score, index_id in zip(scores[0], indices[0]):
                if index_id < 0:
                    continue
                raw_results.append((float(score), meta_rows[int(index_id)]))
            self.raw_search_cache[cache_key] = raw_results

        compact: List[Dict[str, Any]] = []
        for score, row in self.raw_search_cache[cache_key]:
            metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
            if self.exclude_same_instance and canonical_id(metadata.get("instance_id")) == instance_id:
                continue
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


class NullMemorySearcher:
    def search(self, *, user_id: str, instance_id: str, query: str) -> List[Dict[str, Any]]:
        return []


def extract_section(text: str, name: str, next_name: Optional[str] = None) -> str:
    start_match = re.search(rf"(?im)^\[{re.escape(name)}\]\s*$", text)
    if not start_match:
        raise InvalidAgentOutput(f"Missing [{name}] section.")
    start = start_match.end()
    if next_name:
        next_match = re.search(rf"(?im)^\[{re.escape(next_name)}\]\s*$", text[start:])
        if not next_match:
            raise InvalidAgentOutput(f"Missing [{next_name}] section.")
        return text[start : start + next_match.start()].strip()
    return text[start:].strip()


def parse_fields(section: str, fields: Sequence[str]) -> Dict[str, str]:
    pattern = re.compile(
        r"(?im)^(" + "|".join(re.escape(field) for field in fields) + r"):\s*"
    )
    matches = list(pattern.finditer(section))
    found = {match.group(1).lower() for match in matches}
    missing = [field for field in fields if field.lower() not in found]
    if missing:
        raise InvalidAgentOutput(f"Missing fields: {missing}")
    values: Dict[str, str] = {}
    for index, match in enumerate(matches):
        key = match.group(1).lower()
        value_start = match.end()
        value_end = matches[index + 1].start() if index + 1 < len(matches) else len(section)
        values[key] = section[value_start:value_end].strip()
    return values


def parse_slot_refs(text: str) -> List[str]:
    value = canonical_id(text)
    if not value or value.upper() == "NONE":
        return []
    return [part.strip() for part in re.split(r"[,;]", value) if part.strip()]


def first_ask_action(action: str, *, had_multiple_targets: bool) -> str:
    if ";" in action:
        return action.split(";", 1)[0].strip()
    if had_multiple_targets:
        question_match = re.match(r"(?s)(.+?\?)(?:\s+|$)", action)
        if question_match:
            return question_match.group(1).strip()
    return action.strip()


def slot_ref_key(value: Any) -> str:
    text = canonical_id(value).casefold()
    text = re.sub(r"[_\-\s]+", " ", text)
    text = re.sub(r"[^a-z0-9 ]+", "", text)
    return re.sub(r"\s+", " ", text).strip()


def slot_ref_number(value: Any) -> Optional[int]:
    text = canonical_id(value).casefold()
    match = re.fullmatch(r"s[_\-\s]?0*(\d+)", text)
    if not match:
        return None
    return int(match.group(1))


def canonical_slot_id_ref(value: Any) -> Optional[str]:
    number = slot_ref_number(value)
    if number is None:
        return None
    return f"s_{number:02d}"


def resolve_one_slot_ref(
    slot_ref: str,
    *,
    by_id: Dict[str, Dict[str, Any]],
    by_name: Dict[str, List[str]],
    ordered_ids: Sequence[str],
    field_name: str,
) -> Optional[str]:
    direct = canonical_id(slot_ref)
    if direct in by_id:
        return direct

    normalized_id = canonical_slot_id_ref(direct)
    if normalized_id and normalized_id in by_id:
        return normalized_id
    slot_number = slot_ref_number(direct)
    if slot_number is not None:
        ordinal_index = 0 if slot_number == 0 else slot_number - 1
        if 0 <= ordinal_index < len(ordered_ids):
            return ordered_ids[ordinal_index]

    matches = by_name.get(slot_ref_key(direct), [])
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise InvalidAgentOutput(
            f"{field_name} reference {slot_ref!r} is ambiguous: {', '.join(matches)}"
        )
    return None


def resolve_slot_refs(
    slot_refs: Sequence[str],
    active_slots: Sequence[Dict[str, Any]],
    *,
    field_name: str,
    fallback_refs: Optional[Sequence[str]] = None,
    prefer_fallback_refs: bool = False,
) -> List[str]:
    by_id = slot_by_id(active_slots)
    ordered_ids = [
        canonical_id(slot.get("slot_id"))
        for slot in active_slots
        if canonical_id(slot.get("slot_id"))
    ]
    by_name: Dict[str, List[str]] = {}
    for slot in active_slots:
        slot_id = canonical_id(slot.get("slot_id"))
        slot_name = canonical_id(slot.get("slot_name"))
        if slot_id and slot_name:
            by_name.setdefault(slot_ref_key(slot_name), []).append(slot_id)

    resolved: List[str] = []
    for index, slot_ref in enumerate(slot_refs):
        primary_resolved_ref = resolve_one_slot_ref(
            slot_ref,
            by_id=by_id,
            by_name=by_name,
            ordered_ids=ordered_ids,
            field_name=field_name,
        )

        fallback_ref = (
            canonical_id(fallback_refs[index])
            if fallback_refs is not None and index < len(fallback_refs)
            else ""
        )
        fallback_resolved_ref: Optional[str] = None
        if fallback_ref:
            fallback_resolved_ref = resolve_one_slot_ref(
                fallback_ref,
                by_id=by_id,
                by_name=by_name,
                ordered_ids=ordered_ids,
                field_name=field_name,
            )

        if (
            prefer_fallback_refs
            and fallback_resolved_ref is not None
            and canonical_slot_id_ref(fallback_ref) is None
        ):
            resolved.append(fallback_resolved_ref)
            continue
        if primary_resolved_ref is not None:
            resolved.append(primary_resolved_ref)
            continue
        if fallback_resolved_ref is not None:
            resolved.append(fallback_resolved_ref)
            continue

        known_refs = sorted(
            {
                canonical_id(slot.get("slot_id"))
                for slot in active_slots
                if canonical_id(slot.get("slot_id"))
            }
            | {
                canonical_id(slot.get("slot_name"))
                for slot in active_slots
                if canonical_id(slot.get("slot_name"))
            }
        )
        hint = f"; known slots: {', '.join(known_refs)}" if known_refs else ""
        raise InvalidAgentOutput(f"{field_name} references unknown slot {slot_ref!r}{hint}")
    return resolved


def normalize_slot_ids(slot_ids: Sequence[str]) -> str:
    return ", ".join(slot_ids) if slot_ids else "NONE"


def parse_newly_activated(text: str) -> Tuple[List[Tuple[str, str]], str]:
    value = canonical_id(text)
    if not value or value.upper() == "NONE":
        return [], "NONE"
    specs: List[Tuple[str, str]] = []
    rendered_parts: List[str] = []
    for part in [part.strip() for part in value.split(";") if part.strip()]:
        if "|" not in part:
            raise InvalidAgentOutput(
                "newly_activated_slots must use 'slot | purpose' pairs separated by semicolons."
            )
        slot_name, purpose = [piece.strip() for piece in part.split("|", 1)]
        if not slot_name or not purpose:
            raise InvalidAgentOutput("newly_activated_slots contains an empty slot or purpose.")
        specs.append((slot_name, purpose))
        rendered_parts.append(f"{slot_name} | {purpose}")
    return specs, "; ".join(rendered_parts) if rendered_parts else "NONE"


def action_slot_refs(action: str) -> List[str]:
    refs: List[str] = []
    for part in query_parts(action):
        slot_ref = part.split(":", 1)[0].strip() if ":" in part else part.strip()
        if slot_ref:
            refs.append(slot_ref)
    return refs


def parse_agent_output(raw_output: str) -> AgentStep:
    plan_section = extract_section(raw_output, "PLAN", "EXECUTE")
    execute_section = extract_section(raw_output, "EXECUTE")
    plan_fields = parse_fields(
        plan_section,
        ["reasoning", "covered_slot_ids", "newly_activated_slots"],
    )
    execute_fields = parse_fields(execute_section, ["type", "target_slot_ids", "action"])

    reasoning = canonical_id(plan_fields["reasoning"])
    action = canonical_id(execute_fields["action"])
    execute_type = canonical_id(execute_fields["type"]).upper()
    if not reasoning:
        raise InvalidAgentOutput("reasoning is empty.")
    if execute_type not in {"RETRIEVE", "ASK", "STOP"}:
        raise InvalidAgentOutput(f"Unsupported execute type: {execute_type!r}")
    if not action:
        raise InvalidAgentOutput("action is empty.")

    covered_slot_ids = parse_slot_refs(plan_fields["covered_slot_ids"])
    newly_specs, newly_text = parse_newly_activated(plan_fields["newly_activated_slots"])
    target_slot_ids = parse_slot_refs(execute_fields["target_slot_ids"])

    if execute_type == "RETRIEVE" and not target_slot_ids:
        raise InvalidAgentOutput("RETRIEVE requires at least one target_slot_id.")
    if execute_type == "ASK" and not target_slot_ids:
        raise InvalidAgentOutput("ASK requires at least one target_slot_id.")
    if execute_type == "ASK":
        had_multiple_targets = len(target_slot_ids) > 1
        if had_multiple_targets:
            target_slot_ids = target_slot_ids[:1]
        action = first_ask_action(action, had_multiple_targets=had_multiple_targets)
        if not action:
            raise InvalidAgentOutput("ASK action is empty after taking the first question.")
    if execute_type == "STOP" and target_slot_ids:
        raise InvalidAgentOutput("STOP must use target_slot_ids: NONE.")

    return AgentStep(
        reasoning=reasoning,
        covered_slot_ids=covered_slot_ids,
        covered_slot_text=normalize_slot_ids(covered_slot_ids),
        newly_activated_specs=newly_specs,
        newly_activated_text=newly_text,
        execute_type=execute_type,
        target_slot_ids=target_slot_ids,
        action=action,
        raw_output=raw_output,
    )


def next_slot_id(active_slots: Sequence[Dict[str, Any]]) -> str:
    max_index = 0
    for slot in active_slots:
        match = re.fullmatch(r"s_(\d+)", canonical_id(slot.get("slot_id")))
        if match:
            max_index = max(max_index, int(match.group(1)))
    return f"s_{max_index + 1:02d}"


def slot_by_id(active_slots: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {
        canonical_id(slot.get("slot_id")): slot
        for slot in active_slots
        if isinstance(slot, dict) and canonical_id(slot.get("slot_id"))
    }


def add_new_slots(
    active_slots: List[Dict[str, Any]],
    specs: Sequence[Tuple[str, str]],
) -> List[Dict[str, Any]]:
    updated = copy.deepcopy(active_slots)
    existing_names = {
        canonical_id(slot.get("slot_name")).casefold()
        for slot in updated
        if canonical_id(slot.get("slot_name"))
    }
    for slot_name, purpose in specs:
        if slot_name.casefold() in existing_names:
            continue
        slot_id = next_slot_id(updated)
        updated.append(
            {
                "slot_id": slot_id,
                "slot_name": slot_name,
                "purpose": purpose,
                "state": "uncovered",
                "value": None,
                "memory_check": "unchecked",
                "ask_check": "unasked",
                "source": "none",
            }
        )
        existing_names.add(slot_name.casefold())
    return updated


def cover_slots(
    active_slots: List[Dict[str, Any]],
    covered_slot_ids: Sequence[str],
    *,
    dialogue_answers_by_slot: Dict[str, str],
    retrieved_by_slot: Dict[str, List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    updated = copy.deepcopy(active_slots)
    by_id = slot_by_id(updated)
    for slot_id in covered_slot_ids:
        slot = by_id.get(slot_id)
        if slot is None:
            raise InvalidAgentOutput(f"covered_slot_ids references unknown slot {slot_id!r}")
        value: Optional[str] = None
        source: Optional[str] = None
        if slot_id in dialogue_answers_by_slot and dialogue_answers_by_slot[slot_id].strip():
            value = dialogue_answers_by_slot[slot_id].strip()
            source = "dialogue"
        elif retrieved_by_slot.get(slot_id):
            first_memory = retrieved_by_slot[slot_id][0]
            value = canonical_id(first_memory.get("value"))
            source = "memory"
        elif slot.get("state") == "covered" and isinstance(slot.get("value"), str):
            value = slot["value"]
            source = canonical_id(slot.get("source")) or "dialogue"
        if not value or source not in {"dialogue", "memory"}:
            raise InvalidAgentOutput(
                f"Cannot cover {slot_id}: no dialogue answer or retrieved memory supports it."
            )
        slot["state"] = "covered"
        slot["value"] = value
        slot["source"] = source
    return updated


def mark_action_checked(
    active_slots: List[Dict[str, Any]],
    execute_type: str,
    target_slot_ids: Sequence[str],
) -> List[Dict[str, Any]]:
    updated = copy.deepcopy(active_slots)
    by_id = slot_by_id(updated)
    for slot_id in target_slot_ids:
        slot = by_id.get(slot_id)
        if slot is None:
            raise InvalidAgentOutput(f"execute.target_slot_ids references unknown slot {slot_id!r}")
        if execute_type == "RETRIEVE":
            slot["memory_check"] = "checked"
        elif execute_type == "ASK":
            slot["ask_check"] = "asked"
    return updated


def validate_target_slot_ids(active_slots: Sequence[Dict[str, Any]], target_slot_ids: Sequence[str]) -> None:
    by_id = slot_by_id(active_slots)
    for slot_id in target_slot_ids:
        if slot_id not in by_id:
            raise InvalidAgentOutput(f"target_slot_ids references unknown slot {slot_id!r}")


def render_agent_prompt(
    template_text: str,
    *,
    task: str,
    user_profile: str,
    step_index: int,
    ask_count: int,
    retrieve_count: int,
    active_slots: Sequence[Dict[str, Any]],
    new_retrieved_memory: str,
    dialogue_history: Sequence[Dict[str, str]],
) -> str:
    template = Template(template_text)
    return template.render(
        task=task,
        user_profile=user_profile,
        user_memory_profile=user_profile,
        step_index=step_index,
        ask_count=ask_count,
        retrieve_count=retrieve_count,
        active_slots_json=active_slots_json(active_slots),
        new_retrieved_memory=new_retrieved_memory,
        recent_dialogue=dialogue_for_prompt(dialogue_history),
    ).strip()


def render_user_sim_prompt(
    template_text: str,
    *,
    task: str,
    persona: str,
    dialogue_history: Sequence[Dict[str, str]],
    agent_question: str,
    targets: Sequence[Dict[str, str]],
) -> str:
    template = Template(template_text)
    return template.render(
        initial_query=task,
        simulated_user_persona=persona,
        dialogue_history=dialogue_for_prompt(dialogue_history),
        agent_question=agent_question,
        elicitation_targets_json=json_dumps(list(targets), indent=2),
    ).strip()


def query_parts(action: str) -> List[str]:
    return [part.strip() for part in action.split(";") if part.strip()]


def query_for_slot(action_part: str, slot: Dict[str, Any]) -> str:
    if ":" in action_part:
        query = action_part.split(":", 1)[1].strip()
        if query:
            return query
    action_part = action_part.strip()
    if action_part:
        return action_part
    return canonical_id(slot.get("slot_name")) or canonical_id(slot.get("slot_id"))


def compact_memory_for_prompt(memory: Dict[str, Any]) -> Dict[str, str]:
    return {
        "slot_name": canonical_id(memory.get("slot_name")),
        "purpose": canonical_id(memory.get("purpose")),
        "value": canonical_id(memory.get("value")),
    }


def render_retrieved_memory(blocks: Sequence[Dict[str, Any]]) -> str:
    if not blocks:
        return "NONE"
    if all(not block["memories"] for block in blocks):
        return NO_USER_MEMORY
    rendered: List[str] = []
    for block in blocks:
        memories = [compact_memory_for_prompt(memory) for memory in block["memories"]]
        rendered.append(
            f"{block['slot_id']} | {block['query']}:\n"
            + json_dumps(memories, indent=2)
        )
    return "\n".join(rendered)


def retrieve_for_step(
    *,
    searcher: Any,
    instance: InstanceData,
    active_slots: Sequence[Dict[str, Any]],
    target_slot_ids: Sequence[str],
    action: str,
) -> Tuple[str, Dict[str, List[Dict[str, Any]]]]:
    by_id = slot_by_id(active_slots)
    parts = query_parts(action)
    blocks: List[Dict[str, Any]] = []
    retrieved_by_slot: Dict[str, List[Dict[str, Any]]] = {}
    for index, slot_id in enumerate(target_slot_ids):
        slot = by_id[slot_id]
        part = parts[index] if index < len(parts) else action
        query = query_for_slot(part, slot)
        memories = searcher.search(
            user_id=instance.user_id,
            instance_id=instance.instance_id,
            query=query,
        )
        retrieved_by_slot[slot_id] = memories
        blocks.append({"slot_id": slot_id, "query": query, "memories": memories})
    return render_retrieved_memory(blocks), retrieved_by_slot


def build_agent_output(step: AgentStep) -> Dict[str, Any]:
    return {
        "plan": {
            "reasoning": step.reasoning,
            "covered_slot_ids": step.covered_slot_text,
            "newly_activated_slots": step.newly_activated_text,
        },
        "execute": {
            "type": step.execute_type,
            "target_slot_ids": list(step.target_slot_ids),
            "action": step.action,
        },
    }


def generate_agent_step_with_retries(
    *,
    backend: Any,
    prompt: str,
    max_retries: int,
) -> Tuple[Optional[AgentStep], int, str, str]:
    max_retries = max(0, max_retries)
    last_raw_output = ""
    last_error = ""
    for retry_count in range(0, max_retries + 1):
        try:
            raw_output = backend.generate(prompt)
            last_raw_output = raw_output
            return parse_agent_output(raw_output), retry_count, last_raw_output, ""
        except Exception as exc:
            last_error = str(exc)
            if "raw_output" not in locals():
                last_raw_output = ""
            time.sleep(0.2)
    return None, max_retries, last_raw_output, last_error


def step_status(success: bool, retry_count: int, max_retries: int) -> str:
    label = "success" if success else "fail"
    return f"{label}(retry={retry_count}/{max_retries})"


def log(message: str) -> None:
    print(message, flush=True)


def output_open_mode(path: Path, *, overwrite: bool, append: bool) -> str:
    if overwrite and append:
        raise ValueError("--overwrite and --append are mutually exclusive.")
    if append:
        return "a"
    if path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {path}. Use --overwrite or --append.")
    return "w"


def rollout_instance(
    *,
    instance: InstanceData,
    profile: str,
    profile_source_instance_id: Optional[str],
    persona: str,
    agent_template: str,
    user_template: str,
    agent_backend: Any,
    user_backend: Any,
    searcher: Any,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    active_slots: List[Dict[str, Any]] = []
    dialogue_history: List[Dict[str, str]] = []
    dialogue_answers_by_slot: Dict[str, str] = {}
    new_retrieved_memory = "NONE"
    retrieved_by_slot: Dict[str, List[Dict[str, Any]]] = {}
    ask_count = 0
    retrieve_count = 0
    total_agent_retries = 0
    rollout: List[Dict[str, Any]] = []
    final_status = "max_step_index"

    for step_index in range(args.max_step_index + 1):
        log(
            f"  step={step_index} start "
            f"ask_count={ask_count} retrieve_count={retrieve_count} "
            f"active_slots={len(active_slots)}"
        )
        step_input = {
            "step_index": step_index,
            "ask_count": ask_count,
            "retrieve_count": retrieve_count,
            "active_slots": copy.deepcopy(active_slots),
            "new_retrieved_memory": new_retrieved_memory,
            "recent_dialogue": dialogue_for_prompt(dialogue_history),
        }
        prompt = render_agent_prompt(
            agent_template,
            task=instance.task,
            user_profile=profile,
            step_index=step_index,
            ask_count=ask_count,
            retrieve_count=retrieve_count,
            active_slots=active_slots,
            new_retrieved_memory=new_retrieved_memory,
            dialogue_history=dialogue_history,
        )
        parsed_step: Optional[AgentStep] = None
        next_active_slots: Optional[List[Dict[str, Any]]] = None
        last_raw_output = ""
        last_trace_id = ""
        last_error = ""
        retry_count = 0
        for retry_count in range(0, args.max_agent_retries + 1):
            try:
                raw_output = agent_backend.generate(prompt)
                last_raw_output = raw_output
                last_trace_id = canonical_id(getattr(agent_backend, "last_trace_id", ""))
                candidate_step = parse_agent_output(raw_output)
                candidate_slots = add_new_slots(active_slots, candidate_step.newly_activated_specs)
                candidate_step.covered_slot_ids = resolve_slot_refs(
                    candidate_step.covered_slot_ids,
                    candidate_slots,
                    field_name="covered_slot_ids",
                )
                candidate_step.covered_slot_text = normalize_slot_ids(candidate_step.covered_slot_ids)
                candidate_step.target_slot_ids = resolve_slot_refs(
                    candidate_step.target_slot_ids,
                    candidate_slots,
                    field_name="target_slot_ids",
                    fallback_refs=action_slot_refs(candidate_step.action),
                    prefer_fallback_refs=True,
                )
                candidate_slots = cover_slots(
                    candidate_slots,
                    candidate_step.covered_slot_ids,
                    dialogue_answers_by_slot=dialogue_answers_by_slot,
                    retrieved_by_slot=retrieved_by_slot,
                )
                validate_target_slot_ids(candidate_slots, candidate_step.target_slot_ids)
                candidate_slots = mark_action_checked(
                    candidate_slots,
                    candidate_step.execute_type,
                    candidate_step.target_slot_ids,
                )
                parsed_step = candidate_step
                next_active_slots = candidate_slots
                last_error = ""
                break
            except Exception as exc:
                last_error = str(exc)
                log(
                    f"  step={step_index} retry={retry_count}/{args.max_agent_retries} "
                    f"agent_invalid={clip(last_error, 240)}"
                )
                time.sleep(0.2)

        total_agent_retries += retry_count
        if parsed_step is None or next_active_slots is None:
            rollout.append(
                {
                    "input": step_input,
                    "output": None,
                    "meta": {
                        "status": step_status(False, retry_count, args.max_agent_retries),
                        "raw_input": prompt,
                        "last_raw_output": last_raw_output or last_error,
                        "trace_id": last_trace_id,
                    },
                }
            )
            final_status = "agent_invalid_output"
            log(
                f"  step={step_index} fail "
                f"status={step_status(False, retry_count, args.max_agent_retries)} "
                f"error={clip(last_error, 240)}"
            )
            break

        rollout.append(
            {
                "input": step_input,
                "output": build_agent_output(parsed_step),
                "meta": {
                    "status": step_status(True, retry_count, args.max_agent_retries),
                    "raw_input": prompt,
                    "last_raw_output": last_raw_output,
                    "trace_id": last_trace_id,
                },
            }
        )
        active_slots = next_active_slots
        log(
            f"  step={step_index} ok "
            f"status={step_status(True, retry_count, args.max_agent_retries)} "
            f"type={parsed_step.execute_type} "
            f"targets={normalize_slot_ids(parsed_step.target_slot_ids)} "
            f"covered={parsed_step.covered_slot_text}"
        )

        if parsed_step.execute_type == "STOP":
            final_status = "stopped"
            log(f"  step={step_index} stop action={clip(parsed_step.action, 240)}")
            break
        if step_index >= args.max_step_index:
            final_status = "max_step_index"
            log(f"  step={step_index} max_step_index reached")
            break

        if parsed_step.execute_type == "RETRIEVE":
            retrieve_count += 1
            new_retrieved_memory, retrieved_by_slot = retrieve_for_step(
                searcher=searcher,
                instance=instance,
                active_slots=active_slots,
                target_slot_ids=parsed_step.target_slot_ids,
                action=parsed_step.action,
            )
            hit_count = sum(len(memories) for memories in retrieved_by_slot.values())
            log(
                f"  step={step_index} retrieve_done "
                f"queries={len(parsed_step.target_slot_ids)} memories={hit_count}"
            )
        elif parsed_step.execute_type == "ASK":
            ask_count += 1
            agent_question = parsed_step.action
            log(f"  step={step_index} ask question={clip(agent_question, 240)}")
            user_prompt = render_user_sim_prompt(
                user_template,
                task=instance.task,
                persona=persona,
                dialogue_history=dialogue_history,
                agent_question=agent_question,
                targets=instance.user_sim_targets,
            )
            user_answer = user_backend.generate(user_prompt).strip()
            rollout[-1]["meta"]["user_sim_raw_input"] = user_prompt
            rollout[-1]["meta"]["user_sim_raw_output"] = user_answer
            log(f"  step={step_index} user answer={clip(user_answer, 240)}")
            dialogue_history.append(
                {
                    "slot_id": parsed_step.target_slot_ids[0],
                    "agent": agent_question,
                    "user": user_answer,
                }
            )
            for slot_id in parsed_step.target_slot_ids:
                dialogue_answers_by_slot[slot_id] = user_answer
            new_retrieved_memory = "NONE"
            retrieved_by_slot = {}
        else:
            raise AssertionError(f"Unsupported execute type: {parsed_step.execute_type}")

    return {
        "instance_id": maybe_int(instance.instance_id),
        "task_id": instance.task_id,
        "user_id": instance.user_id,
        "task": instance.task,
        "user_profile": profile,
        "profile_source_instance_id": maybe_int(profile_source_instance_id)
        if profile_source_instance_id
        else None,
        "dialogue_history": [
            {"agent": turn.get("agent", ""), "user": turn.get("user", "")}
            for turn in dialogue_history
        ],
        "final_active_slots": copy.deepcopy(active_slots),
        "total_steps": len(rollout),
        "total_agent_retries": total_agent_retries,
        "final_status": final_status,
        "rollout": rollout,
    }


def validate_dry_run(args: argparse.Namespace) -> None:
    requested = requested_instance_ids(args)
    instances = load_instances(args.target_dir, requested, args.sample_k)
    profiles = load_profiles(args.profile_file)
    profiles_by_user = load_profiles_by_user(args.profile_file)
    personas = load_personas(args.persona_file)
    agent_template = args.agent_prompt.read_text(encoding="utf-8")
    user_template = args.user_sim_prompt.read_text(encoding="utf-8")
    if "{{ task }}" not in agent_template:
        raise ValueError(f"Agent prompt does not look like the expected template: {args.agent_prompt}")
    if "{{ agent_question }}" not in user_template:
        raise ValueError(f"User simulator prompt missing agent_question: {args.user_sim_prompt}")
    manifest_path = args.faiss_dir / "faiss_manifest.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if not canonical_id(manifest.get("model")):
            raise ValueError(f"FAISS manifest missing model: {manifest_path}")
    else:
        print(f"Warning: FAISS manifest not found: {manifest_path}")
    missing_profiles = sum(
        1
        for instance in instances
        if choose_profile_for_instance(
            instance=instance,
            profiles_by_instance=profiles,
            profiles_by_user=profiles_by_user,
            seed=args.profile_seed,
        )[0]
        == NO_VALUE_PROFILE
    )
    missing_personas = sum(
        1 for instance in instances if canonical_id(personas.get(instance.instance_id)) == ""
    )
    print(
        "dry_run_ok "
        f"instances={len(instances)} "
        f"missing_profiles={missing_profiles} "
        f"missing_personas={missing_personas} "
        f"faiss_dir={args.faiss_dir}"
    )


def build_backends(args: argparse.Namespace) -> Tuple[Any, Any, Any]:
    if args.mock_backends:
        return MockAgentBackend(), MockUserBackend(), NullMemorySearcher()
    if not args.user_sim_base_url:
        raise ValueError("--user-sim-base-url is required unless --mock-backends is set.")
    agent_backend = LocalCausalLMBackend(
        model_name_or_path=args.agent_model,
        adapter_path=args.agent_adapter,
        cache_dir=DEFAULT_MODEL_CACHE_DIR,
        device_map=args.agent_device_map,
        max_new_tokens=args.agent_max_new_tokens,
        temperature=args.agent_temperature,
        top_p=args.agent_top_p,
        agent_gpus=args.agent_gpus,
    )
    user_backend = OpenAIChatBackend(
        base_url=args.user_sim_base_url,
        model=args.user_sim_model,
        api_key=args.user_sim_api_key,
        timeout=args.user_sim_timeout,
        max_tokens=args.user_sim_max_tokens,
        temperature=args.user_sim_temperature,
        top_p=args.user_sim_top_p,
    )
    searcher = FaissMemorySearcher(
        faiss_dir=args.faiss_dir,
        model_cache_dir=args.faiss_model_cache_dir,
        device=args.faiss_device,
        search_k=args.faiss_search_k,
        top_k=args.faiss_top_k,
        exclude_same_instance=not args.include_same_instance_memory,
    )
    return agent_backend, user_backend, searcher


def main() -> None:
    args = parse_args()
    if args.dry_run:
        validate_dry_run(args)
        return

    requested = requested_instance_ids(args)
    instances = load_instances(args.target_dir, requested, args.sample_k)
    profiles = load_profiles(args.profile_file)
    profiles_by_user = load_profiles_by_user(args.profile_file)
    personas = load_personas(args.persona_file)
    agent_template = args.agent_prompt.read_text(encoding="utf-8")
    user_template = args.user_sim_prompt.read_text(encoding="utf-8")
    agent_backend, user_backend, searcher = build_backends(args)

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    mode = output_open_mode(args.output_jsonl, overwrite=args.overwrite, append=args.append)
    with args.output_jsonl.open(mode, encoding="utf-8") as output_file:
        for index, instance in enumerate(instances, start=1):
            profile, profile_source_instance_id = choose_profile_for_instance(
                instance=instance,
                profiles_by_instance=profiles,
                profiles_by_user=profiles_by_user,
                seed=args.profile_seed,
            )
            persona = personas.get(instance.instance_id, NO_VALUE_PROFILE) or NO_VALUE_PROFILE
            print(
                f"[{index}/{len(instances)}] instance_id={instance.instance_id} "
                f"task_id={instance.task_id} user_id={instance.user_id} "
                f"profile_source={profile_source_instance_id or 'NO_VALUE'}",
                flush=True,
            )
            row = rollout_instance(
                instance=instance,
                profile=profile,
                profile_source_instance_id=profile_source_instance_id,
                persona=persona,
                agent_template=agent_template,
                user_template=user_template,
                agent_backend=agent_backend,
                user_backend=user_backend,
                searcher=searcher,
                args=args,
            )
            output_file.write(json_dumps(row) + "\n")
            output_file.flush()
            print(
                f"  final_status={row['final_status']} "
                f"total_steps={row['total_steps']} "
                f"total_agent_retries={row['total_agent_retries']}",
                flush=True,
            )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        raise
