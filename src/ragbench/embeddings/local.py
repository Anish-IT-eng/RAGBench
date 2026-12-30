from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class LocalTransformerEmbedder:
    """CPU-first local embedding engine using Hugging Face `transformers` directly.

    Implements attention-mask-aware mean pooling and optional L2 normalization,
    matching the documented pooling approach for `all-MiniLM-L6-v2` without
    requiring `sentence-transformers`.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_EMBEDDING_MODEL,
        device: str = "cpu",
        max_length: int = 256,
        normalize: bool = True,
        _tokenizer: Any = None,
        _model: Any = None,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.max_length = max_length
        self.normalize = normalize

        t0 = time.perf_counter()
        if _tokenizer is not None and _model is not None:
            self._tokenizer = _tokenizer
            self._model = _model
        else:
            from transformers import AutoModel, AutoTokenizer

            self._tokenizer = _tokenizer if _tokenizer is not None else AutoTokenizer.from_pretrained(model_id)
            self._model = _model if _model is not None else AutoModel.from_pretrained(model_id)
        self._model.to(self.device)
        self._model.eval()
        self.load_time_s = time.perf_counter() - t0

        cfg = getattr(self._model, "config", None)
        self.embedding_dim: int = int(getattr(cfg, "hidden_size", 384))
        rev = getattr(cfg, "_commit_hash", None)
        if not rev and _model is None:
            try:
                from huggingface_hub import HfApi

                rev = HfApi().model_info(model_id).sha
            except Exception:
                rev = None
        self.model_revision: str = str(rev or "unknown")

    def encode(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        """Encode a sequence of texts into float32 embeddings of shape (N, D)."""
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")
        if not texts:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        import torch
        import torch.nn.functional as F

        batches: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                batch_texts = list(texts[start : start + batch_size])
                encoded = self._tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                encoded = {k: v.to(self.device) for k, v in encoded.items()}
                outputs = self._model(**encoded)
                token_embeddings = outputs.last_hidden_state
                attention_mask = encoded["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()
                summed = torch.sum(token_embeddings * attention_mask, dim=1)
                counts = torch.clamp(attention_mask.sum(dim=1), min=1e-9)
                pooled = summed / counts
                if self.normalize:
                    pooled = F.normalize(pooled, p=2, dim=1)
                arr = pooled.cpu().numpy().astype(np.float32, copy=False)
                batches.append(arr)

        embeddings = np.vstack(batches) if len(batches) > 1 else batches[0]
        self._validate_embeddings(embeddings, expected_count=len(texts))
        return embeddings

    def _validate_embeddings(self, embeddings: np.ndarray, expected_count: int) -> None:
        if embeddings.ndim != 2 or embeddings.shape[0] != expected_count:
            raise ValueError(
                f"Unexpected embedding shape {embeddings.shape}; expected ({expected_count}, D)."
            )
        if embeddings.dtype != np.float32:
            raise ValueError(f"Expected float32 embeddings, got {embeddings.dtype}.")
        if not np.isfinite(embeddings).all():
            raise ValueError("Embeddings contain NaN or infinite values.")
        if self.normalize and expected_count > 0:
            norms = np.linalg.norm(embeddings, axis=1)
            if not np.allclose(norms, 1.0, atol=1e-4):
                raise ValueError(f"Normalized embeddings have invalid L2 norms: min={norms.min()}, max={norms.max()}.")


_EMBEDDER_CACHE: dict[tuple[str, str, int, bool], LocalTransformerEmbedder] = {}


def get_embedder(
    model_id: str = DEFAULT_EMBEDDING_MODEL,
    device: str = "cpu",
    max_length: int = 256,
    normalize: bool = True,
) -> LocalTransformerEmbedder:
    """Return a cached LocalTransformerEmbedder instance to avoid reloading models."""
    key = (model_id, device, max_length, normalize)
    if key not in _EMBEDDER_CACHE:
        _EMBEDDER_CACHE[key] = LocalTransformerEmbedder(
            model_id=model_id,
            device=device,
            max_length=max_length,
            normalize=normalize,
        )
    return _EMBEDDER_CACHE[key]
