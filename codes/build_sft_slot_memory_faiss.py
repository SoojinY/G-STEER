#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import importlib
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from utils import common
from utils.paths import package_root


PROJECT_ROOT = package_root()
DEFAULT_MEMORY_DIR = PROJECT_ROOT / "balanced/offline_sft_slot_memory"
DEFAULT_BY_USER_DIR = DEFAULT_MEMORY_DIR / "by_user"
DEFAULT_OUTPUT_DIR = DEFAULT_MEMORY_DIR / "faiss_by_user"
DEFAULT_MODEL = "sentence-transformers/all-mpnet-base-v2"
DEFAULT_MODEL_CACHE_DIR = PROJECT_ROOT / "models"
MANIFEST_NAME = "faiss_manifest.json"
TEXT_FIELD = "text"
METRIC = "cosine"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build one cosine FAISS index per user from slot-memory JSONL shards.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--by-user-dir", type=Path, default=DEFAULT_BY_USER_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="SentenceTransformer model name or local model path.",
    )
    parser.add_argument(
        "--model-cache-dir",
        type=Path,
        default=DEFAULT_MODEL_CACHE_DIR,
        help="SentenceTransformer/HuggingFace cache directory.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--device",
        default=None,
        help="SentenceTransformer device, e.g. cuda:0 or cpu.",
    )
    return parser.parse_args()


def shard_sort_key(path: Path) -> Tuple[int, Any]:
    return common.user_sort_key(path.stem)


def import_required(module_name: str, install_hint: str) -> Any:
    try:
        return importlib.import_module(module_name)
    except Exception as exc:
        raise RuntimeError(
            f"Missing dependency {module_name!r}. Install it first, for example:\n"
            f"  {install_hint}"
        ) from exc


def selected_shards(by_user_dir: Path) -> List[Path]:
    if not by_user_dir.exists():
        raise FileNotFoundError(f"User shard directory does not exist: {by_user_dir}")

    shards = sorted(
        [path for path in by_user_dir.glob("*.jsonl") if path.is_file()],
        key=shard_sort_key,
    )
    if not shards:
        raise ValueError(f"No user JSONL shards found in {by_user_dir}.")
    return shards


def validate_rows(path: Path, rows: Sequence[Dict[str, Any]]) -> Tuple[str, List[str]]:
    if not rows:
        raise ValueError(f"User shard is empty: {path}")

    user_ids = set()
    texts: List[str] = []
    for index, row in enumerate(rows):
        metadata = row.get("metadata")
        if not isinstance(metadata, dict):
            raise ValueError(f"{path}:{index + 1} is missing metadata object.")

        user_id = common.canonical_id(metadata.get("user_id"))
        if not user_id:
            raise ValueError(f"{path}:{index + 1} is missing metadata.user_id.")
        user_ids.add(user_id)

        text = row.get(TEXT_FIELD)
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{path}:{index + 1} has empty {TEXT_FIELD!r} field.")
        texts.append(text.strip())

    if len(user_ids) != 1:
        raise ValueError(f"User shard must contain exactly one user_id: {path}, got {sorted(user_ids)}")

    user_id = next(iter(user_ids))
    if common.safe_user_filename(user_id) != path.stem:
        raise ValueError(
            f"Shard filename/user_id mismatch: path={path.name}, metadata.user_id={user_id!r}"
        )
    return user_id, texts


def encode_texts(model: Any, texts: Sequence[str], batch_size: int) -> Any:
    return model.encode(
        list(texts),
        batch_size=batch_size,
        convert_to_numpy=True,
        show_progress_bar=len(texts) >= batch_size,
    )


def build_cosine_index(faiss: Any, embeddings: Any) -> Tuple[Any, int]:
    numpy = import_required("numpy", "pip install numpy")

    vectors = numpy.asarray(embeddings, dtype="float32")
    if vectors.ndim != 2 or vectors.shape[0] == 0 or vectors.shape[1] == 0:
        raise ValueError(f"Embeddings must have shape [N, D], got {vectors.shape!r}.")

    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index, vectors.shape[1]


def output_paths(output_dir: Path, user_id: str) -> Tuple[Path, Path]:
    filename = common.safe_user_filename(user_id)
    return output_dir / f"{filename}.faiss", output_dir / f"{filename}.meta.jsonl"


def build_manifest(
    *,
    output_dir: Path,
    model_name: str,
    model_cache_dir: Path,
    user_entries: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    return {
        "faiss_layout": "one_index_per_user",
        "output_dir": str(output_dir.resolve()),
        "model": model_name,
        "model_cache_dir": str(model_cache_dir.resolve()),
        "metric": METRIC,
        "text_field": TEXT_FIELD,
        "total_users": len(user_entries),
        "total_vectors": sum(int(entry["vector_count"]) for entry in user_entries),
        "users": list(user_entries),
    }


def main() -> None:
    args = parse_args()
    shards = selected_shards(args.by_user_dir)
    validated = []
    for shard in shards:
        rows = common.read_jsonl_rows(shard)
        user_id, texts = validate_rows(shard, rows)
        validated.append((shard, user_id, rows, texts))

    faiss = import_required("faiss", "pip install faiss-cpu")
    sentence_transformers = import_required(
        "sentence_transformers",
        "pip install sentence-transformers",
    )

    model_kwargs: Dict[str, Any] = {}
    if args.device:
        model_kwargs["device"] = args.device
    args.model_cache_dir.mkdir(parents=True, exist_ok=True)
    model = sentence_transformers.SentenceTransformer(
        args.model,
        cache_folder=str(args.model_cache_dir),
        **model_kwargs,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    user_entries: List[Dict[str, Any]] = []
    for shard, user_id, rows, texts in validated:
        embeddings = encode_texts(model, texts, args.batch_size)
        index, dimension = build_cosine_index(faiss, embeddings)
        index_path, meta_path = output_paths(args.output_dir, user_id)
        faiss.write_index(index, str(index_path))
        common.write_jsonl_atomic(meta_path, rows)

        user_entries.append(
            {
                "user_id": user_id,
                "namespace": user_id,
                "source_jsonl": str(shard.resolve()),
                "index_path": str(index_path.resolve()),
                "metadata_path": str(meta_path.resolve()),
                "vector_count": len(rows),
                "dimension": dimension,
            }
        )
        print(f"Wrote {user_id}: {len(rows)} vectors -> {index_path}")

    manifest_path = args.output_dir / MANIFEST_NAME
    common.write_json_atomic(
        manifest_path,
        build_manifest(
            output_dir=args.output_dir,
            model_name=args.model,
            model_cache_dir=args.model_cache_dir,
            user_entries=sorted(
                user_entries,
                key=lambda row: common.user_sort_key(row["user_id"]),
            ),
        ),
    )
    print(f"Wrote manifest to {manifest_path}")


if __name__ == "__main__":
    main()
