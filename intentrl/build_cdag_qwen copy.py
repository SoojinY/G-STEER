#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import json
import math
import argparse
from pathlib import Path
from dataclasses import dataclass, asdict, field
from typing import Any, Dict, List, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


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


def write_json(path: str, obj: Any):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_jsonl(path: str, rows: List[Dict[str, Any]]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def safe_read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def guess_field(d: Dict[str, Any], candidates: List[str], default=None):
    for k in candidates:
        if k in d and d[k] is not None:
            return d[k]
    return default


def guess_example_id(ex: Dict[str, Any], idx: int) -> str:
    return str(
        guess_field(ex, ["id", "example_id", "qid", "query_id"], default=idx)
    )


def slugify(text: str, max_len: int = 80) -> str:
    text = str(text)
    text = re.sub(r"\s+", "_", text.strip())
    text = re.sub(r"[^a-zA-Z0-9가-힣_\-]+", "", text)
    return text[:max_len] if text else "item"


def clip(text: str, n: int = 500) -> str:
    text = text or ""
    return text if len(text) <= n else text[:n] + " ..."


# =========================================================
# Prompt file registry
# =========================================================

class PromptRegistry:
    """
    prompts/
      1_query_simplification_shallow_intent
      2_deep_intent_generation
      ...
      9_summary_agent
    """
    FILES = {
        1: "1_query_simplification_shallow_intent",
        2: "2_deep_intent_generation",
        3: "3_base_graph_construction",
        4: "4_graph_expansion",
        5: "5_proactive_agent",
        6: "6_reward_scoring",
        7: "7_penalty_calculation",
        8: "8_user_simulator",
        9: "9_summary_agent",
    }

    def __init__(self, prompts_root: str):
        self.prompts_root = Path(prompts_root)
        if not self.prompts_root.exists():
            raise FileNotFoundError(f"Prompt root not found: {prompts_root}")

        self.prompts: Dict[int, str] = {}
        for stage, fname in self.FILES.items():
            fpath = self.prompts_root / fname
            if not fpath.exists():
                raise FileNotFoundError(f"Missing prompt file: {fpath}")
            self.prompts[stage] = safe_read_text(str(fpath))

    def get(self, stage: int) -> str:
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


# =========================================================
# JSON parsing
# =========================================================

def try_parse_json(text: str) -> Optional[Any]:
    text = text.strip()

    try:
        return json.loads(text)
    except Exception:
        pass

    m = re.search(r"```json\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        try:
            return json.loads(m.group(1).strip())
        except Exception:
            pass

    m = re.search(r"(\{.*\}|\[.*\])", text, flags=re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            pass

    return None


def ensure_list_of_str(x: Any) -> List[str]:
    if x is None:
        return []
    if isinstance(x, list):
        return [str(v).strip() for v in x if str(v).strip()]
    if isinstance(x, str):
        items = re.split(r"\n+|^\-\s+|^\d+\.\s+", x, flags=re.MULTILINE)
        return [it.strip() for it in items if it.strip()]
    return [str(x).strip()]


def safe_float(x: Any, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return default


# =========================================================
# C-DAG data classes
# =========================================================

@dataclass
class Node:
    node_id: str
    node_type: str
    text: str
    stage: int
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Edge:
    source: str
    target: str
    edge_type: str
    score: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CDAG:
    example_id: str
    query: str
    persona: Optional[str]
    context: Optional[str]
    task: Optional[str]
    nodes: List[Node] = field(default_factory=list)
    edges: List[Edge] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def add_node(self, node_type: str, text: str, stage: int, **metadata) -> str:
        node_id = f"{node_type}_{len(self.nodes)}"
        self.nodes.append(Node(node_id, node_type, text, stage, metadata))
        return node_id

    def add_edge(self, source: str, target: str, edge_type: str, score: Optional[float] = None, **metadata):
        self.edges.append(Edge(source, target, edge_type, score, metadata))

    def to_dict(self):
        return {
            "example_id": self.example_id,
            "query": self.query,
            "persona": self.persona,
            "context": self.context,
            "task": self.task,
            "nodes": [asdict(n) for n in self.nodes],
            "edges": [asdict(e) for e in self.edges],
            "metadata": self.metadata,
        }


# =========================================================
# Stage wrapper
# =========================================================

class StageRunner:
    SYSTEM_PROMPT = (
        "You are a careful research-planning assistant. "
        "Follow the provided prompt faithfully. "
        "Return ONLY valid JSON that matches the requested schema."
    )

    def __init__(self, backend: QwenBackend, prompts: PromptRegistry):
        self.backend = backend
        self.prompts = prompts

    def _fill_prompt(self, template: str, payload: Dict[str, Any], schema: Dict[str, Any]) -> str:
        text = template

        replacements = {
            "{query}": payload.get("query", "") or "",
            "{persona}": payload.get("persona", "") or "",
            "{context}": payload.get("context", "") or "",
            "{task}": payload.get("task", "") or "",
            "{shallow_intent}": payload.get("shallow_intent", "") or "",
            "{selected_clarification}": payload.get("selected_clarification", "") or "",
            "{simulated_user_response}": payload.get("simulated_user_response", "") or "",
            "{rubrics_str}": payload.get("rubrics_str", "") or "",
        }
        for k, v in replacements.items():
            text = text.replace(k, v)

        text += (
            "\n\n### RUNTIME_PAYLOAD ###\n"
            + json.dumps(payload, ensure_ascii=False, indent=2)
            + "\n\n### OUTPUT_SCHEMA ###\n"
            + json.dumps(schema, ensure_ascii=False, indent=2)
            + "\n\nReturn ONLY JSON."
        )
        return text

    def run(self, stage: int, payload: Dict[str, Any], schema: Dict[str, Any]) -> Dict[str, Any]:
        prompt = self._fill_prompt(self.prompts.get(stage), payload, schema)
        raw = self.backend.generate(self.SYSTEM_PROMPT, prompt)
        parsed = try_parse_json(raw)
        if isinstance(parsed, dict):
            return parsed
        return {"raw_text": raw}


# =========================================================
# Main builder
# =========================================================

class CDAGBuilder:
    def __init__(self, runner: StageRunner, max_candidates: int = 5):
        self.runner = runner
        self.max_candidates = max_candidates

    def build_one(self, ex: Dict[str, Any], idx: int) -> CDAG:
        example_id = guess_example_id(ex, idx)
        query = guess_field(ex, ["query", "question", "prompt", "user_query"])
        persona = guess_field(ex, ["persona", "user_profile", "profile", "user_persona"])
        context = guess_field(ex, ["context", "user_context", "history", "memory"])
        task = guess_field(ex, ["task", "goal", "instruction"])

        if query is None:
            raise ValueError(f"Example {example_id}: query field not found")

        g = CDAG(example_id, str(query), persona, context, task)

        root_id = g.add_node("root_query", str(query), 0)

        base_payload = {
            "query": query,
            "persona": persona,
            "context": context,
            "task": task,
        }

        # Stage 1
        s1 = self.runner.run(
            1,
            base_payload,
            {"shallow_intent": "string"}
        )
        shallow_intent = s1.get("shallow_intent", clip(json.dumps(s1, ensure_ascii=False), 300))
        s1_id = g.add_node("shallow_intent", shallow_intent, 1, raw=s1)
        g.add_edge(root_id, s1_id, "simplifies")

        # Stage 2
        s2_payload = {**base_payload, "shallow_intent": shallow_intent}
        s2 = self.runner.run(
            2,
            s2_payload,
            {"deep_intents": ["string", "string"]}
        )
        deep_intents = ensure_list_of_str(s2.get("deep_intents"))
        if not deep_intents:
            deep_intents = [shallow_intent]
        deep_ids = []
        for di in deep_intents:
            nid = g.add_node("deep_intent", di, 2)
            g.add_edge(s1_id, nid, "expands_to")
            deep_ids.append(nid)

        # Stage 3
        s3_payload = {**s2_payload, "deep_intents": deep_intents}
        s3 = self.runner.run(
            3,
            s3_payload,
            {
                "ambiguous_slots": ["string"],
                "branches": [
                    {
                        "intent": "string",
                        "missing_info": ["string"]
                    }
                ]
            }
        )
        base_graph_id = g.add_node("base_graph", json.dumps(s3, ensure_ascii=False), 3, raw=s3)
        for nid in deep_ids:
            g.add_edge(nid, base_graph_id, "grounds_in")

        # Stage 4
        s4_payload = {**s3_payload, "base_graph": s3}
        s4 = self.runner.run(
            4,
            s4_payload,
            {"candidate_clarifications": ["string", "string"]}
        )
        candidates = ensure_list_of_str(s4.get("candidate_clarifications"))[:self.max_candidates]
        if not candidates:
            candidates = [f"Could you clarify whether you care most about: {di}?" for di in deep_intents[:self.max_candidates]]

        cand_ids = []
        for cand in candidates:
            nid = g.add_node("clarification_candidate", cand, 4)
            g.add_edge(base_graph_id, nid, "proposes")
            cand_ids.append(nid)

        # Branch expansion for all candidates
        branch_infos = []
        for cand, cand_id in zip(candidates, cand_ids):
            # Stage 8: simulated user response
            s8_payload = {**s4_payload, "selected_clarification": cand}
            s8 = self.runner.run(
                8,
                s8_payload,
                {"user_response": "string"}
            )
            user_resp = s8.get("user_response", "")
            sim_id = g.add_node("simulated_user_response", user_resp, 8, raw=s8)
            g.add_edge(cand_id, sim_id, "elicits")

            # Stage 6: reward
            s6_payload = {
                **s8_payload,
                "simulated_user_response": user_resp,
            }
            s6 = self.runner.run(
                6,
                s6_payload,
                {"reward": 0.0, "reason": "string"}
            )
            reward = safe_float(s6.get("reward"), 0.0)
            reward_id = g.add_node("reward", str(reward), 6, raw=s6)
            g.add_edge(sim_id, reward_id, "rewarded_as", score=reward)

            # Stage 7: penalty
            s7 = self.runner.run(
                7,
                s6_payload,
                {"penalty": 0.0, "reason": "string"}
            )
            penalty = safe_float(s7.get("penalty"), 0.0)
            penalty_id = g.add_node("penalty", str(penalty), 7, raw=s7)
            g.add_edge(sim_id, penalty_id, "penalized_as", score=penalty)

            final_score = reward - penalty
            final_id = g.add_node(
                "branch_score",
                f"{final_score:.4f}",
                7,
                reward=reward,
                penalty=penalty,
                final_score=final_score,
                candidate=cand,
            )
            g.add_edge(reward_id, final_id, "contributes_to")
            g.add_edge(penalty_id, final_id, "contributes_to")

            branch_infos.append({
                "candidate": cand,
                "candidate_node_id": cand_id,
                "simulated_user_response": user_resp,
                "reward": reward,
                "penalty": penalty,
                "final_score": final_score,
            })

        # Stage 5: proactive agent chooses among candidates
        s5_payload = {
            **s4_payload,
            "candidate_clarifications": candidates,
            "branch_infos": branch_infos,
        }
        s5 = self.runner.run(
            5,
            s5_payload,
            {
                "action": "ask_clarification",
                "selected_clarification": "string",
                "reason": "string"
            }
        )
        action = s5.get("action", "ask_clarification")
        selected = s5.get("selected_clarification", candidates[0] if candidates else "")
        action_id = g.add_node("proactive_action", action, 5, raw=s5)
        for cid in cand_ids:
            g.add_edge(cid, action_id, "considered_by")

        selected_id = None
        for cand, cid in zip(candidates, cand_ids):
            if cand == selected:
                selected_id = cid
                break

        if selected_id is not None:
            g.add_edge(action_id, selected_id, "selects")

        # Best-by-score
        best_branch = max(branch_infos, key=lambda x: x["final_score"]) if branch_infos else None

        # Stage 9: summary
        s9_payload = {
            **base_payload,
            "shallow_intent": shallow_intent,
            "deep_intents": deep_intents,
            "base_graph": s3,
            "candidate_clarifications": candidates,
            "agent_action": action,
            "agent_selected_clarification": selected,
            "best_branch": best_branch,
            "branch_infos": branch_infos,
        }
        s9 = self.runner.run(
            9,
            s9_payload,
            {"summary": "string"}
        )
        summary = s9.get("summary", clip(json.dumps(s9, ensure_ascii=False), 500))
        summary_id = g.add_node("summary", summary, 9, raw=s9)
        g.add_edge(action_id, summary_id, "summarizes")

        g.metadata = {
            "example_id": example_id,
            "agent_choice": {
                "action": action,
                "selected_clarification": selected,
            },
            "best_branch": best_branch,
            "all_branches": branch_infos,
            "raw_example": ex,
        }
        return g


# =========================================================
# Flattened output
# =========================================================

def flatten_graph(g: CDAG) -> Dict[str, Any]:
    return {
        "example_id": g.example_id,
        "query": g.query,
        "persona": g.persona,
        "context": g.context,
        "task": g.task,
        "agent_action": g.metadata.get("agent_choice", {}).get("action"),
        "agent_selected_clarification": g.metadata.get("agent_choice", {}).get("selected_clarification"),
        "best_branch": g.metadata.get("best_branch"),
        "all_branches": g.metadata.get("all_branches", []),
    }


# =========================================================
# CLI
# =========================================================

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--intentrl-root", type=str, required=True,
                    help="IntentRL repo root, containing prompts/")
    ap.add_argument("--input", type=str, required=True,
                    help="PDR-Bench input jsonl")
    ap.add_argument("--output-dir", type=str, required=True)
    ap.add_argument("--model-path", type=str, default="Qwen/Qwen2.5-32B-Instruct",
                    help="HF model name or local path")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--max-samples", type=int, default=-1)
    ap.add_argument("--max-candidates", type=int, default=5)
    return ap.parse_args()


def main():
    args = parse_args()

    prompts_root = os.path.join(args.intentrl_root, "prompts")
    registry = PromptRegistry(prompts_root)
    backend = QwenBackend(
        model_name_or_path=args.model_path,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )
    runner = StageRunner(backend, registry)
    builder = CDAGBuilder(runner, max_candidates=args.max_candidates)

    rows = read_jsonl(args.input)
    if args.max_samples > 0:
        rows = rows[:args.max_samples]

    graph_dir = os.path.join(args.output_dir, "graphs")
    os.makedirs(graph_dir, exist_ok=True)

    flat_rows = []
    for i, ex in enumerate(rows):
        ex_id = guess_example_id(ex, i)
        print(f"[{i+1}/{len(rows)}] building C-DAG for example_id={ex_id}")
        try:
            g = builder.build_one(ex, i)
            write_json(os.path.join(graph_dir, f"{slugify(ex_id)}.json"), g.to_dict())
            flat_rows.append(flatten_graph(g))
        except Exception as e:
            flat_rows.append({
                "example_id": ex_id,
                "error": str(e),
                "raw_example": ex,
            })

    write_jsonl(os.path.join(args.output_dir, "cdag_flattened.jsonl"), flat_rows)
    write_json(os.path.join(args.output_dir, "run_config.json"), vars(args))
    print(f"Done. Outputs saved to: {args.output_dir}")


if __name__ == "__main__":
    main()