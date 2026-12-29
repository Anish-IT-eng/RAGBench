from pathlib import Path

import numpy as np

from ragbench.caching.cache import EmbeddingCache, build_embedding_cache_key


def test_cache_key_invalidation_on_config_change():
    base = dict(
        dataset_fingerprint="fp1",
        chunking_method="fixed",
        chunk_size=256,
        chunk_overlap=32,
        chunk_unit="words",
        model_id="sentence-transformers/all-MiniLM-L6-v2",
        model_revision="rev1",
        normalize=True,
        max_length=256,
    )
    k1 = build_embedding_cache_key(**base)
    assert k1 == build_embedding_cache_key(**base)

    for field, val in [
        ("dataset_fingerprint", "fp2"),
        ("chunking_method", "sentence"),
        ("chunk_size", 128),
        ("chunk_overlap", 16),
        ("model_revision", "rev2"),
        ("normalize", False),
    ]:
        modified = dict(base)
        modified[field] = val
        assert build_embedding_cache_key(**modified) != k1


def test_embedding_cache_roundtrip(tmp_path: Path):
    cache = EmbeddingCache(tmp_path)
    arr = np.array([[0.6, 0.8], [1.0, 0.0]], dtype=np.float32)
    key = "test_key_001"

    assert cache.load(key) is None
    cache.save(key, arr, metadata={"model_id": "test"})
    loaded = cache.load(key, expected_rows=2)
    assert loaded is not None
    assert loaded.dtype == np.float32
    assert np.allclose(loaded, arr)
    assert cache.load(key, expected_rows=99) is None
