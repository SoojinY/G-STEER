#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
from typing import Any, Dict, List, Optional


DEFAULT_BASE_URL = "https://api.openai.com/v1"
QWEN3_MIN_TRANSFORMERS_VERSION = (4, 51, 0)


def version_tuple(version_text: str) -> tuple:
    parts = []
    for part in re.split(r"[.+-]", version_text):
        if part.isdigit():
            parts.append(int(part))
            continue
        match = re.match(r"(\d+)", part)
        if match:
            parts.append(int(match.group(1)))
    return tuple(parts)


def version_at_least(version_text: str, minimum: tuple) -> bool:
    current_parts = list(version_tuple(version_text))
    while len(current_parts) < len(minimum):
        current_parts.append(0)
    return tuple(current_parts[: len(minimum)]) >= minimum


class QwenBackend:
    def __init__(
        self,
        model_name_or_path: str,
        max_new_tokens: int = 4096,
        temperature: float = 0.0,
        top_p: float = 1.0,
        cache_dir: Optional[str] = None,
        device_map: Optional[str] = "auto",
    ):
        try:
            import transformers
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "QwenBackend requires both torch and transformers to be installed "
                "in the current Python environment."
            ) from exc

        self.model_name_or_path = model_name_or_path
        self.is_qwen3 = "qwen3" in model_name_or_path.lower()
        if (
            self.is_qwen3
            and not version_at_least(
                transformers.__version__,
                QWEN3_MIN_TRANSFORMERS_VERSION,
            )
        ):
            minimum = ".".join(str(part) for part in QWEN3_MIN_TRANSFORMERS_VERSION)
            raise ImportError(
                f"{model_name_or_path} requires transformers>={minimum}; "
                f"found transformers=={transformers.__version__}."
            )

        self.torch = torch
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p

        tokenizer_kwargs: Dict[str, Any] = {"trust_remote_code": True}
        model_kwargs: Dict[str, Any] = {
            "torch_dtype": "auto",
            "trust_remote_code": True,
        }
        if cache_dir:
            tokenizer_kwargs["cache_dir"] = cache_dir
            model_kwargs["cache_dir"] = cache_dir
        if device_map:
            model_kwargs["device_map"] = device_map

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            **tokenizer_kwargs,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            **model_kwargs,
        )

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        chat_template_kwargs: Dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        if self.is_qwen3:
            chat_template_kwargs["enable_thinking"] = False
        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            **chat_template_kwargs,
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


class OpenAIBackend:
    def __init__(
        self,
        *,
        model: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        max_output_tokens: int = 4096,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        use_chat_completions: bool = False,
    ):
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "OpenAIBackend requires the openai package. Install it in the "
                "active environment, or run from the project environment that has it."
            ) from exc

        self.model = model
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.use_chat_completions = use_chat_completions

        resolved_api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not resolved_api_key:
            raise ValueError("OPENAI_API_KEY is required for GPT generation/validation.")

        resolved_base_url = base_url or os.environ.get("BASE_URL") or DEFAULT_BASE_URL
        self.client = OpenAI(api_key=resolved_api_key, base_url=resolved_base_url)

    @property
    def batch_endpoint(self) -> str:
        if self.use_chat_completions:
            return "/v1/chat/completions"
        return "/v1/responses"

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        if self.use_chat_completions:
            return self._generate_with_chat_completions(system_prompt, user_prompt)
        try:
            return self._generate_with_responses(system_prompt, user_prompt)
        except AttributeError:
            return self._generate_with_chat_completions(system_prompt, user_prompt)

    def build_request_body(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        if self.use_chat_completions:
            return self._build_chat_completions_request(system_prompt, user_prompt)
        return self._build_responses_request(system_prompt, user_prompt)

    def _build_responses_request(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        request: Dict[str, Any] = {
            "model": self.model,
            "input": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_output_tokens": self.max_output_tokens,
        }
        if self.temperature is not None:
            request["temperature"] = self.temperature
        if self.top_p is not None:
            request["top_p"] = self.top_p
        return request

    def _generate_with_responses(self, system_prompt: str, user_prompt: str) -> str:
        request = self._build_responses_request(system_prompt, user_prompt)
        response = self.client.responses.create(**request)
        output_text = getattr(response, "output_text", None)
        if output_text:
            return output_text.strip()
        return self._extract_responses_text(response).strip()

    def _extract_responses_text(self, response: Any) -> str:
        chunks: List[str] = []
        for item in getattr(response, "output", []) or []:
            for content in getattr(item, "content", []) or []:
                text = getattr(content, "text", None)
                if text:
                    chunks.append(text)
        if chunks:
            return "\n".join(chunks)
        raise ValueError("OpenAI Responses API returned no text output.")

    def _build_chat_completions_request(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> Dict[str, Any]:
        request: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_completion_tokens": self.max_output_tokens,
        }
        if self.temperature is not None:
            request["temperature"] = self.temperature
        if self.top_p is not None:
            request["top_p"] = self.top_p
        return request

    def _generate_with_chat_completions(self, system_prompt: str, user_prompt: str) -> str:
        request = self._build_chat_completions_request(system_prompt, user_prompt)
        response = self.client.chat.completions.create(**request)
        content = response.choices[0].message.content
        if not content:
            raise ValueError("OpenAI Chat Completions API returned no text output.")
        return content.strip()

    def extract_batch_response_text(self, body: Dict[str, Any]) -> str:
        if self.use_chat_completions:
            return self._extract_chat_completions_text_from_body(body)
        return self._extract_responses_text_from_body(body)

    def _extract_responses_text_from_body(self, body: Dict[str, Any]) -> str:
        output_text = body.get("output_text")
        if isinstance(output_text, str) and output_text.strip():
            return output_text.strip()

        chunks: List[str] = []
        for item in body.get("output") or []:
            if not isinstance(item, dict):
                continue
            for content in item.get("content") or []:
                if not isinstance(content, dict):
                    continue
                text = content.get("text")
                if isinstance(text, str) and text:
                    chunks.append(text)
        if chunks:
            return "\n".join(chunks).strip()
        raise ValueError("OpenAI Responses batch output returned no text output.")

    def _extract_chat_completions_text_from_body(self, body: Dict[str, Any]) -> str:
        choices = body.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("OpenAI Chat Completions batch output returned no choices.")
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        if not isinstance(message, dict):
            raise ValueError("OpenAI Chat Completions batch output returned no message.")
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            return content.strip()
        if isinstance(content, list):
            chunks = [
                part["text"]
                for part in content
                if isinstance(part, dict)
                and isinstance(part.get("text"), str)
                and part["text"]
            ]
            if chunks:
                return "\n".join(chunks).strip()
        raise ValueError("OpenAI Chat Completions batch output returned no text output.")
