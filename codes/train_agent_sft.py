#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""LoRA SFT training entrypoint for G-STEER slot-agent data."""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Sequence

from jinja2 import Template

from utils import common
from utils.paths import package_root


PROJECT_ROOT = package_root()
BALANCED_DIR = PROJECT_ROOT / "balanced"
DATA_DIR = BALANCED_DIR / "offline_sft_input"
PROMPT_PATH = PROJECT_ROOT / "prompts/4_agent.jinja2"
MODEL_ROOT = PROJECT_ROOT / "models"
OUTPUT_DIR = MODEL_ROOT / "qwen3-8b-lora-agent-sft-balanced"
DEFAULT_TEST_SPLIT = PROJECT_ROOT / "splits/test_split_id_balanced.csv"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", default="Qwen/Qwen3-8B")
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--prompt-path", type=Path, default=PROMPT_PATH)
    p.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    p.add_argument("--model-root", type=Path, default=MODEL_ROOT)
    p.add_argument(
        "--split",
        default="train",
        help="Comma-separated data split to use: train, test, or all. heldout/eval are aliases for test.",
    )
    p.add_argument("--test-split", type=Path, default=DEFAULT_TEST_SPLIT)
    p.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help="Checkpoint path to resume from, or 'last'/'auto' to use the latest checkpoint in output-dir.",
    )
    p.add_argument("--max-examples", type=int, default=500)
    p.add_argument("--max-length", type=int, default=4096)
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--save-strategy", choices=["no", "steps", "epoch"], default="steps")
    p.add_argument("--save-steps", type=int, default=10)
    p.add_argument("--save-total-limit", type=int, default=2)
    p.add_argument("--logging-steps", type=int, default=10)
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--load-in-4bit", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def canonical_id(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return text


def read_split_ids(path: Path) -> set[str]:
    if not path.exists():
        raise FileNotFoundError(f"Split CSV does not exist: {path}")
    import csv

    split_ids: set[str] = set()
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return split_ids
        instance_field = "instance id" if "instance id" in reader.fieldnames else reader.fieldnames[0]
        for row in reader:
            value = canonical_id(row.get(instance_field))
            if value:
                split_ids.add(value)
    return split_ids


def split_names(raw_split: str) -> set[str]:
    names = {part.strip().casefold() for part in raw_split.split(",") if part.strip()}
    return names or {"train"}


def should_include_instance(instance_id: str, *, args: argparse.Namespace, test_ids: set[str]) -> bool:
    names = split_names(args.split)
    test_names = {"test", "heldout", "eval", "evaluation"}
    train_names = {"train"}
    all_names = {"all", "*"}
    allowed = test_names | train_names | all_names
    unknown = names - allowed
    if unknown:
        raise ValueError(
            f"Unsupported --split value(s): {', '.join(sorted(unknown))}. "
            "Use train, test, or all."
        )
    if names & all_names:
        return True
    include_ids: set[str] = set()
    if names & train_names and instance_id not in test_ids:
        return True
    if names & test_names:
        include_ids.update(test_ids)
    return instance_id in include_ids


def csv_or_none(values: Sequence[str]) -> str:
    values = [v for v in values if v]
    return ", ".join(values) if values else "NONE"


def slot_map(slots: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {slot["slot_id"]: slot for slot in slots if isinstance(slot, dict) and slot.get("slot_id")}


def newly_covered(prev_slots: Sequence[Dict[str, Any]], current_slots: Sequence[Dict[str, Any]]) -> List[str]:
    prev = slot_map(prev_slots)
    covered = []
    for slot in current_slots:
        slot_id = slot.get("slot_id")
        if slot.get("state") == "covered" and prev.get(slot_id, {}).get("state") != "covered":
            covered.append(slot_id)
    return covered


def newly_activated(prev_slots: Sequence[Dict[str, Any]], current_slots: Sequence[Dict[str, Any]]) -> List[str]:
    prev_ids = set(slot_map(prev_slots))
    activated = []
    for slot in current_slots:
        if slot.get("slot_id") not in prev_ids:
            activated.append(f"{slot.get('slot_name')} | {slot.get('purpose')}")
    return activated


def plan_delta_text(plan: Dict[str, Any], prev_slots: Sequence[Dict[str, Any]]) -> tuple[str, str]:
    current_slots = plan.get("active_slots", [])
    if not isinstance(current_slots, list):
        current_slots = []

    covered_slot_ids = plan.get("covered_slot_ids")
    if isinstance(covered_slot_ids, str):
        covered_text = covered_slot_ids.strip() or "NONE"
    else:
        covered_text = csv_or_none(newly_covered(prev_slots, current_slots))

    newly_activated_slots = plan.get("newly_activated_slots")
    if isinstance(newly_activated_slots, str):
        activated_text = newly_activated_slots.strip() or "NONE"
    else:
        activated_text = "; ".join(newly_activated(prev_slots, current_slots)) or "NONE"

    return covered_text, activated_text


def target_text(step: Dict[str, Any], prev_slots: Sequence[Dict[str, Any]]) -> str:
    plan = step["plan"]
    execute = step["execute"]
    covered_text, activated_text = plan_delta_text(plan, prev_slots)
    return "\n".join(
        [
            "[PLAN]",
            f"reasoning: {plan.get('reasoning', '').strip()}",
            "",
            f"covered_slot_ids: {covered_text}",
            "",
            f"newly_activated_slots: {activated_text}",
            "",
            "[EXECUTE]",
            f"type: {execute.get('type')}",
            "",
            f"target_slot_ids: {csv_or_none(execute.get('target_slot_ids', []))}",
            "",
            f"action: {execute.get('action', '').strip()}",
        ]
    )


def build_examples(args: argparse.Namespace) -> List[Dict[str, str]]:
    prompt_tmpl = Template(args.prompt_path.read_text(encoding="utf-8"))
    test_ids = read_split_ids(args.test_split)
    examples: List[Dict[str, str]] = []
    for path in sorted(args.data_dir.glob("*.jsonl")):
        if path.name.startswith("_"):
            continue
        path_instance_id = canonical_id(path.stem)
        if path_instance_id and not should_include_instance(
            path_instance_id,
            args=args,
            test_ids=test_ids,
        ):
            continue
        for row in common.read_jsonl_rows(path):
            row_instance_id = canonical_id(row.get("instance_id", path_instance_id))
            if not should_include_instance(
                row_instance_id,
                args=args,
                test_ids=test_ids,
            ):
                continue
            rollout = row["rollout"]
            task = row.get("task", "")
            user_profile = row.get("user_profile", "NO_VALUE")
            for step in rollout:
                step_input = step["input"]
                step_output = step["output"]
                input_slots = step_input.get("active_slots", [])
                prompt = prompt_tmpl.render(
                    task=task,
                    user_memory_profile=user_profile,
                    step_index=step_input.get("step_index", 0),
                    ask_count=step_input.get("ask_count", 0),
                    retrieve_count=step_input.get("retrieve_count", 0),
                    active_slots_json=json.dumps(input_slots, ensure_ascii=False, indent=2),
                    new_retrieved_memory=step_input.get("new_retrieved_memory", "NONE"),
                    recent_dialogue=step_input.get("recent_dialogue", "NONE"),
                ).strip()
                examples.append({"prompt": prompt, "target": target_text(step_output, input_slots)})
                if 0 < args.max_examples <= len(examples):
                    return examples
    return examples


def as_token_id_list(tokenized: Any) -> List[int]:
    if hasattr(tokenized, "keys") and "input_ids" in tokenized:
        tokenized = tokenized["input_ids"]
    if hasattr(tokenized, "tolist"):
        tokenized = tokenized.tolist()
    if tokenized and isinstance(tokenized[0], list):
        tokenized = tokenized[0]
    return list(tokenized)


def chat_ids(tokenizer: Any, messages: List[Dict[str, str]], add_generation_prompt: bool) -> List[int]:
    kwargs = {"tokenize": True, "add_generation_prompt": add_generation_prompt}
    try:
        return as_token_id_list(tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs))
    except TypeError:
        return as_token_id_list(tokenizer.apply_chat_template(messages, **kwargs))


class SFTDataset:
    def __init__(self, examples: Sequence[Dict[str, str]], tokenizer: Any, max_length: int):
        self.examples = list(examples)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        ex = self.examples[idx]
        prompt_ids = chat_ids(self.tokenizer, [{"role": "user", "content": ex["prompt"]}], True)
        full_ids = chat_ids(
            self.tokenizer,
            [{"role": "user", "content": ex["prompt"]}, {"role": "assistant", "content": ex["target"]}],
            False,
        )
        if self.tokenizer.eos_token_id is not None:
            full_ids.append(self.tokenizer.eos_token_id)

        labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]
        input_ids = full_ids[-self.max_length :]
        labels = labels[-self.max_length :]
        return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels}


def collate(batch: Sequence[Dict[str, List[int]]], pad_id: int) -> Dict[str, torch.Tensor]:
    import torch

    max_len = max(len(x["input_ids"]) for x in batch)
    out = {"input_ids": [], "attention_mask": [], "labels": []}
    for x in batch:
        n = max_len - len(x["input_ids"])
        out["input_ids"].append(x["input_ids"] + [pad_id] * n)
        out["attention_mask"].append(x["attention_mask"] + [0] * n)
        out["labels"].append(x["labels"] + [-100] * n)
    return {k: torch.tensor(v, dtype=torch.long) for k, v in out.items()}


def resolve_resume_checkpoint(value: str | None, output_dir: Path) -> str | None:
    if not value:
        return None

    value = value.strip()
    if value.lower() in {"0", "false", "no", "none"}:
        return None

    if value.lower() in {"1", "true", "yes", "last", "auto"}:
        from transformers.trainer_utils import get_last_checkpoint

        checkpoint = get_last_checkpoint(str(output_dir))
        if checkpoint is None:
            raise FileNotFoundError(f"No checkpoint-* directory found under {output_dir}")
        return checkpoint

    checkpoint_path = Path(value).expanduser()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {checkpoint_path}")
    return str(checkpoint_path)


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    args.model_root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(args.model_root))
    os.environ.setdefault("HF_HUB_CACHE", str(args.model_root / "hub"))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(args.model_root))

    examples = build_examples(args)
    random.shuffle(examples)
    print(f"examples={len(examples)}")
    if args.dry_run:
        return

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainerCallback,
        TrainingArguments,
    )

    torch.manual_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, cache_dir=args.model_root, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available() and world_size > 1:
        torch.cuda.set_device(local_rank)
    if local_rank == 0:
        print(
            "distributed="
            f"world_size={world_size}, local_rank={local_rank}, "
            f"cuda_devices={torch.cuda.device_count() if torch.cuda.is_available() else 0}"
        )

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
        model_kwargs["device_map"] = {"": local_rank}
    model = AutoModelForCausalLM.from_pretrained(args.base_model, **model_kwargs)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    if args.load_in_4bit:
        model = prepare_model_for_kbit_training(model)

    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    ds = SFTDataset(examples, tokenizer, args.max_length)
    training_kwargs = {
        "output_dir": args.output_dir,
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr,
        "logging_steps": args.logging_steps,
        "save_strategy": args.save_strategy,
        "save_steps": args.save_steps,
        "save_total_limit": args.save_total_limit,
        "bf16": True,
        "report_to": os.environ.get("REPORT_TO", "none"),
        "run_name": os.environ.get("WANDB_NAME", "qwen3-8b-lora-agent-sft"),
        "remove_unused_columns": False,
        "label_names": ["labels"],
    }
    if world_size > 1:
        training_kwargs["ddp_find_unused_parameters"] = False
    train_args = TrainingArguments(**training_kwargs)

    class RuntimeStepArgsCallback(TrainerCallback):
        def on_train_begin(self, args: TrainingArguments, state: Any, control: Any, **kwargs: Any) -> Any:
            state.compute_steps(args, state.max_steps)
            if state.is_world_process_zero:
                print(
                    "runtime_steps="
                    f"logging_steps={state.logging_steps}, "
                    f"save_steps={state.save_steps}, "
                    f"max_steps={state.max_steps}"
                )
            return control

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=ds,
        data_collator=lambda b: collate(b, tokenizer.pad_token_id),
        callbacks=[RuntimeStepArgsCallback()],
    )
    resume_checkpoint = resolve_resume_checkpoint(args.resume_from_checkpoint, args.output_dir)
    if local_rank == 0:
        print(f"resume_from_checkpoint={resume_checkpoint or 'NONE'}")
    trainer.train(resume_from_checkpoint=resume_checkpoint)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"saved to {args.output_dir}")


if __name__ == "__main__":
    main()
