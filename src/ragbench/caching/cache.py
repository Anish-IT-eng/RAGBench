from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import time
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
    """Compute a deterministic SHA-256 cache key covering all embedding inputs."""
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


def _atomic_replace(src: Path, dst: Path, retries: int = 5) -> None:
    """Replace `dst` with `src`, retrying briefly on transient Windows file-lock errors."""
    for attempt in range(retries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(0.02 * (attempt + 1))


class EmbeddingCache:
    """Disk-backed float32 embedding cache with atomic writes and provenance metadata."""

    def __init__(self, cache_dir: Path | str = "artifacts/cache/embeddings") -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _paths(self, key: str) -> tuple[Path, Path]:
        return self.cache_dir / f"{key}.npy", self.cache_dir / f"{key}.meta.json"

    def load(self, key: str, expected_rows: int | None = None) -> np.ndarray | None:
        npy_path, meta_path = self._paths(key)
        with self._lock:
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

        with self._lock:
            tmp_npy_path: Path | None = None
            tmp_meta_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="wb",
                    dir=self.cache_dir,
                    prefix=f"{key}.",
                    suffix=".tmp.npy",
                    delete=False,
                ) as f:
                    tmp_npy_path = Path(f.name)
                    np.save(f, arr, allow_pickle=False)
                    f.flush()
                _atomic_replace(tmp_npy_path, npy_path)
                tmp_npy_path = None

                meta_payload = {
                    "cache_key": key,
                    "shape": list(arr.shape),
                    "dtype": str(arr.dtype),
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    **(metadata or {}),
                }
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=self.cache_dir,
                    prefix=f"{key}.",
                    suffix=".tmp.meta.json",
                    delete=False,
                ) as mf:
                    tmp_meta_path = Path(mf.name)
                    mf.write(json.dumps(meta_payload, indent=2, sort_keys=True))
                    mf.flush()
                _atomic_replace(tmp_meta_path, meta_path)
                tmp_meta_path = None
            finally:
                for leftover in (tmp_npy_path, tmp_meta_path):
                    if leftover is not None and leftover.exists():
                        leftover.unlink(missing_ok=True)
            return npy_path
