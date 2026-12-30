from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np


@dataclass(slots=True)
class RetrievalOutput:
    """Standardized output returned by any retriever adapter."""

    ids: list[str]
    scores: list[float]
    details: dict[str, Any] = field(default_factory=dict)


class Retriever(Protocol):
    """Lightweight protocol unifying BM25, Dense, and Hybrid retrieval."""

    def retrieve(
        self,
        query_text: str,
        query_embedding: np.ndarray | None,
        top_k: int,
        granularity: str = "document",
    ) -> RetrievalOutput: ...
