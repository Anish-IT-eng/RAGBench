from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def build_embedding_cache_key(
    dataset_fingerprint: str,
    chunking_method: str,
    chunk_size: int,
    chunk_overlap: int,
    chunk_unit: str,
    model_id: str,
    model_revision: str,
    normalize: bool,
    max_length: int,
) -> str:
    payload = {
        "dataset_fingerprint": dataset_fingerprint,
        "chunking_method": chunking_method,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "chunk_unit": chunk_unit,
        "model_id": model_id,
        "model_revision": model_revision,
        "normalize": normalize,
        "max_length": max_length,
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class EmbeddingCache:
    """Disk-backed float32 embedding cache with atomic writes and provenance metadata."""

    def __init__(self, cache_dir: Path | str = "artifacts/cache/embeddings") -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _paths(self, key: str) -> tuple[Path, Path]:
        return self.cache_dir / f"{key}.npy", self.cache_dir / f"{key}.meta.json"

    def load(self, key: str, expected_rows: int | None = None) -> np.ndarray | None:
        npy_path, meta_path = self._paths(key)
        if not npy_path.exists() or not meta_path.exists():
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("cache_key") != key:
                return None
            arr = np.load(npy_path, allow_pickle=False)
            if arr.dtype != np.float32 or arr.ndim != 2:
                return None
            if expected_rows is not None and arr.shape[0] != expected_rows:
                return None
            if not np.isfinite(arr).all():
                return None
            return arr
        except Exception:
            return None

    def save(
        self,
        key: str,
        embeddings: np.ndarray,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        npy_path, meta_path = self._paths(key)
        arr = np.ascontiguousarray(embeddings, dtype=np.float32)

        tmp_npy = self.cache_dir / f"{key}.tmp.npy"
        with tmp_npy.open("wb") as f:
            np.save(f, arr, allow_pickle=False)
        os.replace(tmp_npy, npy_path)

        meta_payload = {
            "cache_key": key,
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "created_at": datetime.now(timezone.utc).isoformat(),
            **(metadata or {}),
        }
        tmp_meta = self.cache_dir / f"{key}.tmp.meta.json"
        tmp_meta.write_text(json.dumps(meta_payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp_meta, meta_path)
        return npy_path
