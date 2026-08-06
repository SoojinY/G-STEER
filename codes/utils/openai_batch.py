#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from utils.common import write_jsonl
from utils.llm import OpenAIBackend


DEFAULT_BATCH_COMPLETION_WINDOW = "24h"
DEFAULT_BATCH_POLL_INTERVAL = 60
BATCH_TERMINAL_STATUSES = {"completed", "failed", "expired", "cancelled"}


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
    with open(path, "w", encoding="utf-8") as file:
        json.dump(batch_metadata(batch), file, ensure_ascii=False, indent=2)
        file.write("\n")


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
    with open(path, "wb") as file:
        file.write(data)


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
    with open(input_path, "rb") as file:
        uploaded_file = backend.client.files.create(file=file, purpose="batch")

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
        with open(path, "r", encoding="utf-8") as file:
            for line in file:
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

