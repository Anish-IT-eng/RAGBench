from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ragbench.embeddings.local import LocalTransformerEmbedder


class _DummyTokenizer:
    def __call__(self, texts, padding=True, truncation=True, max_length=256, return_tensors="pt"):
        n = len(texts)
        input_ids = torch.ones((n, 4), dtype=torch.long)
        attention_mask = torch.tensor([[1, 1, 0, 0] for _ in range(n)], dtype=torch.long)
        return {"input_ids": input_ids, "attention_mask": attention_mask}


class _DummyModel:
    config = SimpleNamespace(hidden_size=4, _commit_hash="dummy_rev_1")

    def to(self, device):
        return self

    def eval(self):
        return self

    def __call__(self, input_ids, attention_mask):
        n, seq_len = input_ids.shape
        hidden = torch.arange(1, n * seq_len * 4 + 1, dtype=torch.float32).reshape(n, seq_len, 4)
        return SimpleNamespace(last_hidden_state=hidden)


def test_embedder_batch_encoding_and_normalization():
    embedder = LocalTransformerEmbedder(
        model_id="dummy",
        normalize=True,
        _tokenizer=_DummyTokenizer(),
        _model=_DummyModel(),
    )
    arr = embedder.encode(["hello", "world", "test"], batch_size=2)
    assert arr.shape == (3, 4)
    assert arr.dtype == np.float32
    assert np.isfinite(arr).all()
    assert np.allclose(np.linalg.norm(arr, axis=1), 1.0, atol=1e-5)
    assert embedder.model_revision == "dummy_rev_1"


def test_embedder_empty_input_and_invalid_batch_size():
    embedder = LocalTransformerEmbedder(
        model_id="dummy",
        _tokenizer=_DummyTokenizer(),
        _model=_DummyModel(),
    )
    empty = embedder.encode([])
    assert empty.shape == (0, 4)
    assert empty.dtype == np.float32

    with pytest.raises(ValueError, match="batch_size"):
        embedder.encode(["hi"], batch_size=0)
