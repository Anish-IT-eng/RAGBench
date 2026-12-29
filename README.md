# RAGBench (Day 2 — Retrieval Foundations)

**Reproducible RAG Retrieval Evaluation Workbench** — *Measure. Compare. Optimize.*

This snapshot reflects **Day 2** of RAGBench, extending Day 1 with sentence-based and section-aware chunking, `Precision@K` and graded `nDCG@K`, local `all-MiniLM-L6-v2` embeddings via `transformers` + `torch`, NumPy exact dense retrieval, Hybrid RRF fusion, and disk-backed embedding caching.

---

## Features Implemented (Days 1–2)
- **Chunking:** `fixed_chunk_documents`, `sentence_chunk_documents`, `section_chunk_documents` (`src/ragbench/chunking/`).
- **Embeddings:** `LocalTransformerEmbedder` (`sentence-transformers/all-MiniLM-L6-v2` via `transformers` + `torch`, attention-mask mean pooling + L2 normalization).
- **Retrieval:** `BM25Retriever` (`rank_bm25`), `DenseRetriever` (`NumPy` float32 exact dot product), and `HybridRRFRetriever` (`reciprocal_rank_fusion`).
- **Evaluation:** `Recall@K`, `Precision@K`, `MRR`, and graded `nDCG@K` with hand-calculated unit tests.
- **Caching & Persistence:** SHA-256 disk-backed `EmbeddingCache` and `SQLiteStore`.

---

## Setup & Tests
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest -v
```
