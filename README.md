# RAGBench (Days 1–2 — Architecture, Baseline & Retrieval Foundations)

**Reproducible RAG Retrieval Evaluation Workbench** — *Measure. Compare. Optimize.*

This repository currently reflects **Day 1 and Day 2** of RAGBench: the core modular-monolith package, SciFact ingestion, fixed/sentence/section chunking, BM25, local `all-MiniLM-L6-v2` embeddings, NumPy exact dense retrieval, Hybrid RRF fusion, `Recall@K`/`Precision@K`/`MRR`/`nDCG@K`, disk-backed embedding caching, and SQLite persistence.

---

## Day 1 — Architecture & Working Baseline

```text
SciFact (BeIR/scifact + qrels)
        │
        ▼
  Ingestion & Validation (scifact.py, domain/validation.py)
        │
        ▼
  Fixed-Size Chunker (chunking/fixed.py)
        │
        ▼
  BM25 Retriever (retrieval/bm25.py)
        │
        ▼
  Evaluation Engine: Recall@K & MRR (evaluation/metrics.py)
        │
        ▼
  SQLite Persistence (storage/sqlite.py)
```

### Historical Day 1 Baseline Results (`BeIR/scifact`, `test` split)
Recorded in the original Day 1 execution (`run_da1ec328eee7` on 2026-12-26), not newly generated results:
- **Dataset:** `BeIR/scifact` + `BeIR/scifact-qrels` (`test` split) — `5,183` documents, `300` test queries (filtered from `1,109` raw), `339` qrels, SHA-256 `03c0fbc4f05fdadca1ce8a2fd0f1fdc28c305335e6eb2dd2fd8cc768d3a4720e`
- **Configuration:** Fixed chunking (`chunk_size=256` words, `chunk_overlap=32`), BM25 (`rank_bm25.BM25Okapi`), `top_k=10`, `seed=42`
- **Chunks Indexed:** `6,639`
- **Retrieval Quality:** `Recall@10 = 0.7640`, `MRR = 0.6195`
- **Query Latency (300 queries after 1 warm-up):** Mean `42.29 ms`, Median `37.62 ms`, P95 `81.45 ms`
- **Stage Timings & Memory:** Dataset load `4.07 s`, Chunking `8.81 s`, BM25 index build `4.52 s`, Total `26.06 s`, Peak traced memory `94.30 MB`

---

## Day 2 — Retrieval Foundations
- **Chunking:** Added `sentence_chunk_documents` (regex boundary heuristic + sentence overlap) and `section_chunk_documents` (Markdown & structured heading hierarchy + single-section fallback).
- **Embeddings:** Added `LocalTransformerEmbedder` (`sentence-transformers/all-MiniLM-L6-v2` via `transformers` + `torch`, attention-mask mean pooling + L2 normalization, `384`-dim `float32`).
- **Dense & Hybrid Retrieval:** Added `DenseRetriever` (`NumPy` exact dot-product baseline) and `HybridRRFRetriever` (`reciprocal_rank_fusion` with configurable `rrf_k` and candidate depths).
- **Evaluation Metrics:** Extended `evaluation/metrics.py` with `Precision@K` and graded `nDCG@K` (`dcg_at_k`, `idcg_at_k`, `ndcg_at_k`) with hand-calculated unit tests.
- **Caching:** Added SHA-256 disk-backed `EmbeddingCache` (`artifacts/cache/embeddings`).
- **Day 2 Unit Tests:** `23 passed in 42.38s` across sentence/section chunking, metrics, embeddings, dense retrieval, hybrid RRF, and caching.

---

## Setup & Tests (Windows)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest -v
python scripts/run_day1_baseline.py
```

---

## Known Limitations (Days 1–2)
- Streamlit dashboard UI, CrossEncoder reranking, and the 12-configuration study are not yet implemented at Day 2.
- **Windows Application Control Restriction:** On the local Windows Anaconda3 environment, Application Control blocks `.pyd` extensions in `pyarrow` (`pyarrow.dataset` and `pyarrow._parquet.pyd`), `faiss`, and `pymupdf`. Consequently, `tests/unit/test_scifact_loader.py` and `scripts/run_day1_baseline.py` fail with `ImportError` on `pd.read_parquet` / `to_parquet` under that policy.
