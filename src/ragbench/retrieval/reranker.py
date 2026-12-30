from __future__ import annotations

import time
from typing import Any, Sequence

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class LocalCrossEncoderReranker:
    """CPU-first CrossEncoder reranker using Hugging Face `transformers` directly."""

    def __init__(
        self,
        model_id: str = DEFAULT_RERANKER_MODEL,
        device: str = "cpu",
        max_length: int = 256,
        batch_size: int = 16,
        _tokenizer: Any = None,
        _model: Any = None,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.max_length = max_length
        self.batch_size = batch_size

        t0 = time.perf_counter()
        if _tokenizer is not None and _model is not None:
            self._tokenizer = _tokenizer
            self._model = _model
        else:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._tokenizer = _tokenizer if _tokenizer is not None else AutoTokenizer.from_pretrained(model_id)
            self._model = (
                _model if _model is not None else AutoModelForSequenceClassification.from_pretrained(model_id)
            )
        self._model.to(self.device)
        self._model.eval()
        self.load_time_s = time.perf_counter() - t0

        cfg = getattr(self._model, "config", None)
        rev = getattr(cfg, "_commit_hash", None)
        if not rev and _model is None:
            try:
                from huggingface_hub import HfApi

                rev = HfApi().model_info(model_id).sha
            except Exception:
                rev = None
        self.model_revision: str = str(rev or "unknown")

    def score_pairs(self, query_text: str, candidate_texts: Sequence[str]) -> list[float]:
        """Score (query, candidate_text) pairs in batches under inference_mode."""
        if not candidate_texts:
            return []
        import torch

        scores: list[float] = []
        with torch.inference_mode():
            for start in range(0, len(candidate_texts), self.batch_size):
                batch_texts = list(candidate_texts[start : start + self.batch_size])
                pairs = [(query_text, doc_text) for doc_text in batch_texts]
                encoded = self._tokenizer(
                    pairs,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                encoded = {k: v.to(self.device) for k, v in encoded.items()}
                logits = self._model(**encoded).logits
                if logits.ndim == 2 and logits.shape[1] == 1:
                    batch_scores = logits.squeeze(-1).cpu().tolist()
                elif logits.ndim == 2:
                    batch_scores = logits[:, 0].cpu().tolist()
                else:
                    batch_scores = logits.cpu().tolist()
                if isinstance(batch_scores, float):
                    batch_scores = [batch_scores]
                scores.extend(float(s) for s in batch_scores)
        return scores

    def rerank(
        self,
        query_text: str,
        candidates: Sequence[tuple[str, str]],
        top_k: int = 10,
    ) -> list[tuple[str, float]]:
        """Rerank (item_id, text) candidates and return top-k (item_id, score)."""
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}.")
        if not candidates:
            return []

        texts = [text for _, text in candidates]
        scores = self.score_pairs(query_text, texts)

        # Deterministic tie-breaking by original candidate index
        indexed = sorted(
            enumerate(zip(candidates, scores)),
            key=lambda x: (-x[1][1], x[0]),
        )
        return [(item_id, score) for _, ((item_id, _), score) in indexed[:top_k]]


_RERANKER_CACHE: dict[tuple[str, str, int, int], LocalCrossEncoderReranker] = {}


def get_reranker(
    model_id: str = DEFAULT_RERANKER_MODEL,
    device: str = "cpu",
    max_length: int = 256,
    batch_size: int = 16,
) -> LocalCrossEncoderReranker:
    """Return a cached LocalCrossEncoderReranker instance."""
    key = (model_id, device, max_length, batch_size)
    if key not in _RERANKER_CACHE:
        _RERANKER_CACHE[key] = LocalCrossEncoderReranker(
            model_id=model_id,
            device=device,
            max_length=max_length,
            batch_size=batch_size,
        )
    return _RERANKER_CACHE[key]
