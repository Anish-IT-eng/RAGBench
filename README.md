# RAGBench (Day 1 — Initial Architecture & Working Baseline)

**Reproducible RAG Retrieval Evaluation Workbench** — *Measure. Compare. Optimize.*

> **Note:** This repository snapshot represents the **initial Day 1 implementation** of RAGBench (`v0.1.0`), focused exclusively on core project structure, domain validation, SciFact ingestion, fixed-size chunking, BM25 retrieval, `Recall@K`/`MRR` evaluation, and SQLite persistence.

---

## Project Overview & Day 1 Architecture
RAGBench is a modular-monolith Python benchmarking workbench for evaluating document retrieval pipelines independently of answer generation.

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

---

## Installation Instructions (Windows)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

## Running Tests & Baseline
```powershell
pytest -v
python scripts/run_day1_baseline.py
```

---

## Historical Day 1 Baseline Results (`BeIR/scifact`, `test` split)
The following metrics are the **historical Day 1 baseline measurements** recorded in the original Day 1 execution (`run_da1ec328eee7` on 2026-12-26), not newly generated results:

- **Dataset:** `BeIR/scifact` + `BeIR/scifact-qrels` (`test` split)
  - Documents: `5,183`
  - Test queries: `300` (filtered from `1,109` raw queries)
  - Relevance judgments (qrels): `339`
  - SHA-256 fingerprint: `03c0fbc4f05fdadca1ce8a2fd0f1fdc28c305335e6eb2dd2fd8cc768d3a4720e`
- **Configuration:** Fixed chunking (`chunk_size=256` words, `chunk_overlap=32`), BM25 (`rank_bm25.BM25Okapi`), `top_k=10`, `seed=42`
- **Chunks Indexed:** `6,639`
- **Retrieval Quality:**
  - `Recall@10`: `0.7640`
  - `MRR`: `0.6195`
- **Query Latency (300 queries after 1 warm-up query):**
  - Mean: `42.29 ms`
  - Median: `37.62 ms`
  - P95: `81.45 ms`
- **Stage Timings & Memory:** Dataset load `4.07 s`, Chunking `8.81 s`, BM25 index build `4.52 s`, Total `26.06 s`, Peak traced memory `94.30 MB`.

---

## Known Day 1 & Windows Environment Limitations
- **Scope at Day 1:** Only fixed-size chunking, BM25 retrieval, `Recall@K`, and `MRR` are implemented. Sentence/section chunking, dense/hybrid retrieval, reranking, and UI dashboards are not part of Day 1.
- **Windows Application Control Restriction:** On the local Windows Anaconda3 environment, Application Control blocks `.pyd` extensions in `pyarrow` (`pyarrow.dataset` and `pyarrow._parquet.pyd`), `faiss`, and `pymupdf`. Consequently, `tests/unit/test_scifact_loader.py` (2 tests) and `scripts/run_day1_baseline.py` fail with `ImportError` on `pd.read_parquet` / `to_parquet` under that policy even though the Day 1 loader code itself is intact (18 of 20 unit/integration tests pass without Parquet).
