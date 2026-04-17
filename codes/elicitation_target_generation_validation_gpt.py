#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import elicitation_target_generation as generation
import elicitation_target_validation as validation


DEFAULT_INPUT = "/lustre/soojiny/User-DR/data/criteria150.jsonl"
DEFAULT_GENERATION_PROMPT = (
    "/lustre/soojiny/User-DR/prompts/0_elicitation_target_construction.jinja2"
)
DEFAULT_VALIDATION_PROMPT = (
    "/lustre/soojiny/User-DR/prompts/1_elicitation_target_validation.jinja2"
)
DEFAULT_OUTPUT_DIR = "/lustre/soojiny/User-DR/data/elicitation_target_valid_gpt"
DEFAULT_MODEL = "gpt-5.4"
DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_GENERATION_TEMPERATURE = 0.7
DEFAULT_VALIDATION_TEMPERATURE = 0.0
DEFAULT_BATCH_COMPLETION_WINDOW = "24h"
DEFAULT_BATCH_POLL_INTERVAL = 60
BATCH_TERMINAL_STATUSES = {"completed", "failed", "expired", "cancelled"}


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate elicitation targets and immediately validate them with GPT, "
            "writing only the final validated outputs."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", type=str, default=DEFAULT_INPUT, help="Input JSONL.")
    parser.add_argument(
        "--generation-prompt",
        type=str,
        default=DEFAULT_GENERATION_PROMPT,
        help="Jinja2 prompt for elicitation target generation.",
    )
    parser.add_argument(
        "--validation-prompt",
        type=str,
        default=DEFAULT_VALIDATION_PROMPT,
        help="Jinja2 prompt for elicitation target validation.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for final validated {instance_id}.json outputs and run summary.",
    )
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="OpenAI model.")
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
        "--sample-k",
        type=int,
        default=-1,
        help="Number of rows to process; use a negative value for all rows.",
    )
    parser.add_argument(
        "--shuffle",
        action="store_true",
        help="Shuffle rows before taking --sample-k.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for --shuffle.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate outputs that already exist.",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=4096,
        help="Output token budget for both generation and validation calls.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help=(
            "Fallback sampling temperature for both stages. Stage-specific "
            "options override this."
        ),
    )
    parser.add_argument(
        "--generation-temperature",
        type=float,
        default=None,
        help="Sampling temperature for generation calls.",
    )
    parser.add_argument(
        "--validation-temperature",
        type=float,
        default=None,
        help="Sampling temperature for validation calls.",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=None,
        help="Nucleus sampling value. Omit by default for GPT model defaults.",
    )
    parser.add_argument(
        "--use-chat-completions",
        action="store_true",
        help="Use Chat Completions instead of the Responses API.",
    )
    parser.add_argument(
        "--batch",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="Use the OpenAI Batch API for cheaper GPT generation/validation.",
    )
    parser.add_argument(
        "--batch-completion-window",
        type=str,
        default=DEFAULT_BATCH_COMPLETION_WINDOW,
        help="OpenAI Batch API completion window.",
    )
    parser.add_argument(
        "--batch-poll-interval",
        type=int,
        default=DEFAULT_BATCH_POLL_INTERVAL,
        help="Seconds between Batch API status checks.",
    )
    parser.add_argument(
        "--batch-job-dir",
        type=str,
        default=None,
        help="Directory for Batch API request/output JSONL artifacts.",
    )
    parser.add_argument(
        "--resume-generation-output",
        type=str,
        default=None,
        help=(
            "Use an existing generation Batch API output JSONL and continue from "
            "validation instead of submitting a new generation batch."
        ),
    )
    parser.add_argument(
        "--resume-generation-errors",
        type=str,
        default=None,
        help="Optional generation Batch API error JSONL to include when resuming.",
    )
    return parser.parse_args()


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def validated_output_shape(path: Path) -> bool:
    return validation.validated_output_shape(path)


def resolve_stage_temperature(
    stage_temperature: Optional[float],
    fallback_temperature: Optional[float],
    default_temperature: float,
) -> float:
    if stage_temperature is not None:
        return stage_temperature
    if fallback_temperature is not None:
        return fallback_temperature
    return default_temperature


def generate_and_validate_for_row(
    *,
    row: Dict[str, Any],
    generation_template_text: str,
    validation_template_text: str,
    generation_backend: OpenAIBackend,
    validation_backend: OpenAIBackend,
) -> Dict[str, Any]:
    generated_payload, _generation_prompt, _generation_raw_output = generation.generate_for_row(
        row=row,
        template_text=generation_template_text,
        backend=generation_backend,
    )
    return validation.validate_for_payload(
        payload=generated_payload,
        template_text=validation_template_text,
        backend=validation_backend,
    )


def result_row(
    *,
    instance_id: Any,
    valid: bool,
    skipped: bool,
    output_path: Path,
    stage: Optional[str],
    target_count: Optional[int],
    kept_count: Optional[int],
    discarded_count: Optional[int],
    error: Optional[str],
) -> Dict[str, Any]:
    return {
        "instance_id": instance_id,
        "valid": valid,
        "skipped": skipped,
        "output_path": str(output_path),
        "stage": stage,
        "target_count": target_count,
        "kept_count": kept_count,
        "discarded_count": discarded_count,
        "error": error,
    }


def sanitize_custom_id(value: Any) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(value)).strip("-")
    return text[:80] or "unknown"


def object_field(obj: Any, name: str) -> Any:
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def plain_json_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): plain_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain_json_value(item) for item in value]
    if hasattr(value, "model_dump"):
        return plain_json_value(value.model_dump())
    if hasattr(value, "to_dict"):
        return plain_json_value(value.to_dict())
    return str(value)


def batch_metadata(batch: Any) -> Dict[str, Any]:
    fields = [
        "id",
        "status",
        "input_file_id",
        "output_file_id",
        "error_file_id",
        "created_at",
        "in_progress_at",
        "finalizing_at",
        "completed_at",
        "failed_at",
        "expired_at",
        "cancelling_at",
        "cancelled_at",
        "expires_at",
        "request_counts",
        "errors",
    ]
    return {field: plain_json_value(object_field(batch, field)) for field in fields}


def write_batch_metadata(path: Path, batch: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(batch_metadata(batch), f, ensure_ascii=False, indent=2)
        f.write("\n")


def write_batch_requests(path: Path, requests: List[Dict[str, Any]]) -> None:
    write_jsonl(path, requests)


def download_batch_file(client: Any, file_id: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = client.files.content(file_id)
    if hasattr(content, "write_to_file"):
        content.write_to_file(str(path))
        return

    if hasattr(content, "read"):
        data = content.read()
    elif hasattr(content, "content"):
        data = content.content
    elif hasattr(content, "text"):
        data = content.text.encode("utf-8")
    elif isinstance(content, (bytes, bytearray)):
        data = bytes(content)
    else:
        data = str(content).encode("utf-8")

    if isinstance(data, str):
        data = data.encode("utf-8")
    with open(path, "wb") as f:
        f.write(data)


def submit_and_wait_batch(
    *,
    backend: OpenAIBackend,
    input_path: Path,
    stage: str,
    completion_window: str,
    poll_interval: int,
    output_path: Path,
    error_path: Path,
) -> Dict[str, Dict[str, Any]]:
    with open(input_path, "rb") as f:
        uploaded_file = backend.client.files.create(file=f, purpose="batch")

    batch = backend.client.batches.create(
        input_file_id=uploaded_file.id,
        endpoint=backend.batch_endpoint,
        completion_window=completion_window,
        metadata={"stage": stage, "script": Path(__file__).name},
    )
    print(
        f"Submitted {stage} batch: batch_id={batch.id}, "
        f"input_file_id={uploaded_file.id}, endpoint={backend.batch_endpoint}"
    )

    last_status: Optional[str] = None
    while True:
        status = object_field(batch, "status")
        if status != last_status:
            print(f"{stage} batch status: {status}")
            last_status = status
        if status in BATCH_TERMINAL_STATUSES:
            break
        time.sleep(max(1, poll_interval))
        batch = backend.client.batches.retrieve(batch.id)

    output_file_id = object_field(batch, "output_file_id")
    error_file_id = object_field(batch, "error_file_id")
    metadata_path = output_path.with_name(f"{output_path.stem}_batch_metadata.json")
    write_batch_metadata(metadata_path, batch)
    print(f"Wrote {stage} batch metadata: {metadata_path}")

    if output_file_id:
        download_batch_file(backend.client, output_file_id, output_path)
        print(f"Downloaded {stage} batch output: {output_path}")

    if error_file_id:
        download_batch_file(backend.client, error_file_id, error_path)
        print(f"Downloaded {stage} batch errors: {error_path}")

    final_status = object_field(batch, "status")
    if final_status != "completed":
        raise RuntimeError(
            f"{stage} batch ended with status={final_status}. "
            f"See batch metadata at {metadata_path}."
        )

    if not output_file_id and not error_file_id:
        raise RuntimeError(
            f"{stage} batch completed but did not provide output_file_id or "
            f"error_file_id. See batch metadata at {metadata_path}."
        )

    return {
        "batch": {
            "id": object_field(batch, "id"),
            "status": object_field(batch, "status"),
            "input_file_id": object_field(batch, "input_file_id"),
            "output_file_id": output_file_id,
            "error_file_id": error_file_id,
        }
    }


def batch_error_message(item: Dict[str, Any]) -> str:
    error = item.get("error")
    if error:
        return json.dumps(error, ensure_ascii=False)
    response = item.get("response")
    if isinstance(response, dict):
        status_code = response.get("status_code")
        body = response.get("body")
        return f"Batch response status_code={status_code}, body={body}"
    return "Batch output line did not include a response body."


def read_batch_text_results(
    *,
    paths: List[Path],
    backend: OpenAIBackend,
) -> Dict[str, Dict[str, Any]]:
    results: Dict[str, Dict[str, Any]] = {}
    for path in paths:
        if not path.exists():
            continue
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                custom_id = item.get("custom_id")
                if not isinstance(custom_id, str) or not custom_id:
                    continue
                response = item.get("response")
                if not isinstance(response, dict):
                    results[custom_id] = {
                        "ok": False,
                        "error": batch_error_message(item),
                    }
                    continue

                status_code = response.get("status_code")
                body = response.get("body")
                if not isinstance(status_code, int) or not 200 <= status_code < 300:
                    results[custom_id] = {
                        "ok": False,
                        "error": batch_error_message(item),
                    }
                    continue
                if not isinstance(body, dict):
                    results[custom_id] = {
                        "ok": False,
                        "error": "Batch response body is not a JSON object.",
                    }
                    continue

                try:
                    results[custom_id] = {
                        "ok": True,
                        "text": backend.extract_batch_response_text(body),
                    }
                except Exception as exc:
                    results[custom_id] = {"ok": False, "error": str(exc)}
    return results


def build_batch_request(
    *,
    custom_id: str,
    backend: OpenAIBackend,
    system_prompt: str,
    user_prompt: str,
) -> Dict[str, Any]:
    return {
        "custom_id": custom_id,
        "method": "POST",
        "url": backend.batch_endpoint,
        "body": backend.build_request_body(system_prompt, user_prompt),
    }


def prepare_generation_batch_records(
    *,
    pending_rows: List[Tuple[int, Dict[str, Any]]],
    total: int,
    generation_template_text: str,
    backend: OpenAIBackend,
    output_dir: Path,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    records: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []
    for display_index, row in pending_rows:
        instance_id = row.get("id")
        output_path = output_dir / f"{instance_id}.json"
        print(f"[{display_index}/{total}] preparing generation batch request {instance_id}")
        try:
            rubric_items, criterion_meta = generation.flatten_criteria(row)
            if not rubric_items:
                raise ValueError(f"No rubric items found for instance_id={instance_id}")
            prompt = generation.render_prompt(
                generation_template_text,
                task_query=str(row.get("task", "")),
                rubric_items=rubric_items,
            )
            custom_id = f"generation-{display_index}-{sanitize_custom_id(instance_id)}"
            records.append(
                {
                    "custom_id": custom_id,
                    "display_index": display_index,
                    "row": row,
                    "criterion_meta": criterion_meta,
                    "output_path": output_path,
                    "request": build_batch_request(
                        custom_id=custom_id,
                        backend=backend,
                        system_prompt=generation.SYSTEM_PROMPT,
                        user_prompt=prompt,
                    ),
                }
            )
        except Exception as exc:
            failures.append(
                result_row(
                    instance_id=instance_id,
                    valid=False,
                    skipped=False,
                    output_path=output_path,
                    stage="generation_prompt",
                    target_count=0,
                    kept_count=0,
                    discarded_count=0,
                    error=str(exc),
                )
            )
            print(f"  failed to prepare generation request: {generation.clip(str(exc), 200)}")
    return records, failures


def parse_generation_batch_outputs(
    *,
    records: List[Dict[str, Any]],
    batch_results: Dict[str, Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    generated_records: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []
    for record in records:
        instance_id = record["row"].get("id")
        batch_result = batch_results.get(record["custom_id"])
        try:
            if batch_result is None:
                raise ValueError("No generation batch result found for custom_id.")
            if not batch_result.get("ok"):
                raise ValueError(str(batch_result.get("error")))

            raw_output = str(batch_result["text"])
            parsed_targets = generation.try_parse_json_array(raw_output)
            if parsed_targets is None:
                raise ValueError("Model output is not a valid JSON array.")
            enriched_targets = generation.validate_and_attach_metadata(
                parsed_targets,
                criterion_meta=record["criterion_meta"],
            )
            record["payload"] = generation.build_output_payload(
                record["row"],
                enriched_targets,
                record["criterion_meta"],
            )
            generated_records.append(record)
        except Exception as exc:
            failures.append(
                result_row(
                    instance_id=instance_id,
                    valid=False,
                    skipped=False,
                    output_path=record["output_path"],
                    stage="generation",
                    target_count=0,
                    kept_count=0,
                    discarded_count=0,
                    error=str(exc),
                )
            )
            print(f"  generation failed for {instance_id}: {generation.clip(str(exc), 200)}")
    return generated_records, failures


def prepare_validation_batch_records(
    *,
    generated_records: List[Dict[str, Any]],
    validation_template_text: str,
    backend: OpenAIBackend,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    records: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []
    for record in generated_records:
        payload = record["payload"]
        instance_id = payload.get("instance_id", record["row"].get("id"))
        try:
            prompt_targets = validation.prompt_targets_from_payload(payload)
            prompt = validation.render_prompt(
                validation_template_text,
                task_query=str(payload.get("task", "")),
                elicitation_targets=prompt_targets,
            )
            custom_id = (
                f"validation-{record['display_index']}-{sanitize_custom_id(instance_id)}"
            )
            validation_record = dict(record)
            validation_record.update(
                {
                    "custom_id": custom_id,
                    "prompt_targets": prompt_targets,
                    "request": build_batch_request(
                        custom_id=custom_id,
                        backend=backend,
                        system_prompt=validation.SYSTEM_PROMPT,
                        user_prompt=prompt,
                    ),
                }
            )
            records.append(validation_record)
        except Exception as exc:
            failures.append(
                result_row(
                    instance_id=instance_id,
                    valid=False,
                    skipped=False,
                    output_path=record["output_path"],
                    stage="validation_prompt",
                    target_count=0,
                    kept_count=0,
                    discarded_count=0,
                    error=str(exc),
                )
            )
            print(f"  failed to prepare validation request: {generation.clip(str(exc), 200)}")
    return records, failures


def parse_validation_batch_outputs(
    *,
    records: List[Dict[str, Any]],
    batch_results: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    for record in records:
        payload = record["payload"]
        instance_id = payload.get("instance_id", record["row"].get("id"))
        batch_result = batch_results.get(record["custom_id"])
        try:
            if batch_result is None:
                raise ValueError("No validation batch result found for custom_id.")
            if not batch_result.get("ok"):
                raise ValueError(str(batch_result.get("error")))

            raw_output = str(batch_result["text"])
            parsed_results = validation.try_parse_json_array(raw_output)
            if parsed_results is None:
                raise ValueError("Model output is not a valid JSON array.")
            validations = validation.validate_model_results(
                parsed_results,
                expected_targets=record["prompt_targets"],
            )
            output_payload = validation.attach_validations(payload, validations)
            validation.write_json(record["output_path"], output_payload)
            valid_stats = output_payload["valid_stats"]
            results.append(
                result_row(
                    instance_id=output_payload.get("instance_id", instance_id),
                    valid=True,
                    skipped=False,
                    output_path=record["output_path"],
                    stage=None,
                    target_count=valid_stats["input_targets_cnt"],
                    kept_count=valid_stats["kept_targets_cnt"],
                    discarded_count=valid_stats["discarded_targets_cnt"],
                    error=None,
                )
            )
        except Exception as exc:
            results.append(
                result_row(
                    instance_id=instance_id,
                    valid=False,
                    skipped=False,
                    output_path=record["output_path"],
                    stage="validation",
                    target_count=0,
                    kept_count=0,
                    discarded_count=0,
                    error=str(exc),
                )
            )
            print(f"  validation failed for {instance_id}: {generation.clip(str(exc), 200)}")
    return results


def run_batch_generation_validation(
    *,
    pending_rows: List[Tuple[int, Dict[str, Any]]],
    total: int,
    generation_template_text: str,
    validation_template_text: str,
    generation_backend: OpenAIBackend,
    validation_backend: OpenAIBackend,
    output_dir: Path,
    batch_job_dir: Optional[str],
    batch_completion_window: str,
    batch_poll_interval: int,
    resume_generation_output: Optional[str],
    resume_generation_errors: Optional[str],
) -> List[Dict[str, Any]]:
    if batch_job_dir:
        batch_dir = Path(batch_job_dir)
    else:
        batch_dir = output_dir / "_batch_gpt" / time.strftime("%Y%m%d-%H%M%S")
    batch_dir.mkdir(parents=True, exist_ok=True)
    print(f"Using OpenAI Batch API artifacts under: {batch_dir}")

    results: List[Dict[str, Any]] = []
    generation_records, failures = prepare_generation_batch_records(
        pending_rows=pending_rows,
        total=total,
        generation_template_text=generation_template_text,
        backend=generation_backend,
        output_dir=output_dir,
    )
    results.extend(failures)
    if not generation_records:
        return results

    generation_input_path = batch_dir / "generation_requests.jsonl"
    generation_output_path = batch_dir / "generation_output.jsonl"
    generation_error_path = batch_dir / "generation_errors.jsonl"
    if resume_generation_output:
        generation_output_path = Path(resume_generation_output)
        print(f"Resuming from existing generation output: {generation_output_path}")
        if resume_generation_errors:
            generation_error_path = Path(resume_generation_errors)
            print(f"Including existing generation errors: {generation_error_path}")
    else:
        for path in (generation_output_path, generation_error_path):
            if path.exists():
                path.unlink()
        write_batch_requests(
            generation_input_path,
            [record["request"] for record in generation_records],
        )
        submit_and_wait_batch(
            backend=generation_backend,
            input_path=generation_input_path,
            stage="generation",
            completion_window=batch_completion_window,
            poll_interval=batch_poll_interval,
            output_path=generation_output_path,
            error_path=generation_error_path,
        )

    generation_batch_results = read_batch_text_results(
        paths=[generation_output_path, generation_error_path],
        backend=generation_backend,
    )
    if resume_generation_output:
        original_record_count = len(generation_records)
        generation_records = [
            record
            for record in generation_records
            if record["custom_id"] in generation_batch_results
        ]
        print(
            "Resume generation output matched "
            f"{len(generation_records)}/{original_record_count} prepared requests."
        )
        if not generation_records:
            print("No prepared generation requests matched the resume output custom_ids.")
            return results

    generated_records, failures = parse_generation_batch_outputs(
        records=generation_records,
        batch_results=generation_batch_results,
    )
    results.extend(failures)
    if not generated_records:
        return results

    validation_records, failures = prepare_validation_batch_records(
        generated_records=generated_records,
        validation_template_text=validation_template_text,
        backend=validation_backend,
    )
    results.extend(failures)
    if not validation_records:
        return results

    validation_input_path = batch_dir / "validation_requests.jsonl"
    validation_output_path = batch_dir / "validation_output.jsonl"
    validation_error_path = batch_dir / "validation_errors.jsonl"
    for path in (validation_output_path, validation_error_path):
        if path.exists():
            path.unlink()
    write_batch_requests(
        validation_input_path,
        [record["request"] for record in validation_records],
    )
    submit_and_wait_batch(
        backend=validation_backend,
        input_path=validation_input_path,
        stage="validation",
        completion_window=batch_completion_window,
        poll_interval=batch_poll_interval,
        output_path=validation_output_path,
        error_path=validation_error_path,
    )

    validation_batch_results = read_batch_text_results(
        paths=[validation_output_path, validation_error_path],
        backend=validation_backend,
    )
    results.extend(
        parse_validation_batch_outputs(
            records=validation_records,
            batch_results=validation_batch_results,
        )
    )
    return results


def main() -> None:
    args = parse_args()
    rows = generation.read_jsonl(args.input)
    selected_rows = generation.select_rows(
        rows,
        args.sample_k,
        shuffle=args.shuffle,
        seed=args.seed,
    )
    generation_template_text = generation.read_text(args.generation_prompt)
    validation_template_text = generation.read_text(args.validation_prompt)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, Any]] = []
    pending_rows: List[Tuple[int, Dict[str, Any]]] = []
    for index, row in enumerate(selected_rows, start=1):
        instance_id = row.get("id")
        output_path = output_dir / f"{instance_id}.json"
        if output_path.exists() and not args.overwrite and validated_output_shape(output_path):
            results.append(
                result_row(
                    instance_id=instance_id,
                    valid=True,
                    skipped=True,
                    output_path=output_path,
                    stage=None,
                    target_count=None,
                    kept_count=None,
                    discarded_count=None,
                    error=None,
                )
            )
            print(f"Skipping instance_id={instance_id}: validated output already exists.")
            continue
        pending_rows.append((index, row))

    generation_temperature = resolve_stage_temperature(
        args.generation_temperature,
        args.temperature,
        DEFAULT_GENERATION_TEMPERATURE,
    )
    validation_temperature = resolve_stage_temperature(
        args.validation_temperature,
        args.temperature,
        DEFAULT_VALIDATION_TEMPERATURE,
    )

    generation_backend: Optional[OpenAIBackend] = None
    validation_backend: Optional[OpenAIBackend] = None
    if pending_rows:
        generation_backend = OpenAIBackend(
            model=args.model,
            api_key=args.api_key,
            base_url=args.base_url,
            max_output_tokens=args.max_output_tokens,
            temperature=generation_temperature,
            top_p=args.top_p,
            use_chat_completions=args.use_chat_completions,
        )
        validation_backend = OpenAIBackend(
            model=args.model,
            api_key=args.api_key,
            base_url=args.base_url,
            max_output_tokens=args.max_output_tokens,
            temperature=validation_temperature,
            top_p=args.top_p,
            use_chat_completions=args.use_chat_completions,
        )
        print(
            "Using temperatures: "
            f"generation={generation_temperature}, validation={validation_temperature}"
        )

    total = len(selected_rows)
    if pending_rows and args.batch:
        assert generation_backend is not None
        assert validation_backend is not None
        results.extend(
            run_batch_generation_validation(
                pending_rows=pending_rows,
                total=total,
                generation_template_text=generation_template_text,
                validation_template_text=validation_template_text,
                generation_backend=generation_backend,
                validation_backend=validation_backend,
                output_dir=output_dir,
                batch_job_dir=args.batch_job_dir,
                batch_completion_window=args.batch_completion_window,
                batch_poll_interval=args.batch_poll_interval,
                resume_generation_output=args.resume_generation_output,
                resume_generation_errors=args.resume_generation_errors,
            )
        )
    else:
        for display_index, row in pending_rows:
            instance_id = row.get("id")
            output_path = output_dir / f"{instance_id}.json"
            print(f"[{display_index}/{total}] generating and validating {instance_id}")
            try:
                assert generation_backend is not None
                assert validation_backend is not None
                output_payload = generate_and_validate_for_row(
                    row=row,
                    generation_template_text=generation_template_text,
                    validation_template_text=validation_template_text,
                    generation_backend=generation_backend,
                    validation_backend=validation_backend,
                )
                validation.write_json(output_path, output_payload)
                valid_stats = output_payload["valid_stats"]
                results.append(
                    result_row(
                        instance_id=output_payload.get("instance_id", instance_id),
                        valid=True,
                        skipped=False,
                        output_path=output_path,
                        stage=None,
                        target_count=valid_stats["input_targets_cnt"],
                        kept_count=valid_stats["kept_targets_cnt"],
                        discarded_count=valid_stats["discarded_targets_cnt"],
                        error=None,
                    )
                )
            except Exception as exc:
                results.append(
                    result_row(
                        instance_id=instance_id,
                        valid=False,
                        skipped=False,
                        output_path=output_path,
                        stage="generation_or_validation",
                        target_count=0,
                        kept_count=0,
                        discarded_count=0,
                        error=str(exc),
                    )
                )
                print(f"  failed: {generation.clip(str(exc), 200)}")

    summary_path = output_dir / "_generation_validation_gpt_results.jsonl"
    write_jsonl(summary_path, results)
    print(f"Done. Final validated outputs saved under: {output_dir}")
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
