# RAGBench Project Status

## Overall Completion Status
**v1.1.1 Release Ready (v1.0.0 & v1.1.0 Releases and Benchmark Data Preserved Intact)**

## Completed Milestones
- **v1.0.0 (Day 1–5):** Modular monolith, SciFact loader, 3 chunkers, BM25/Dense/Hybrid RRF/CrossEncoder, 12-config SciFact study (`artifacts/ragbench.db`, `reports/scifact_12config_results.json`), `README.md`, `SCIFACT_BENCHMARK_STUDY.md`, and `RAGBench-v1.0.0.zip` (SHA-256 `30b209dcc9c6fa5ceface20038be964944e0e9bd7c5c08586e7161df5b2f47b3`).
- **v1.1.0 Upgrades & Hardening:**
  - **H2 (Passage-Level Retrieval):** Added `HybridRRFRetriever.retrieve_chunks()` and passage-level `text_map` in `runner.py`; tested across BM25, Dense, Hybrid, and Hybrid+Reranker.
  - **H3 (Embedding Revision):** Added `HfApi().model_info(model_id).sha` fallback + safe offline fallback in `LocalTransformerEmbedder`.
  - **H4 (Cache & SQLite Reliability):** `EmbeddingCache` uses `NamedTemporaryFile`, `threading.Lock`, and Windows retry-safe `os.replace`; `SQLiteStore` uses `WAL` mode, `timeout=30.0`, `busy_timeout=30000`, and `mark_stale_running_as_failed()`.
  - **Runner & Contracts:** Refactored `run_experiment()` into stage helpers (`_resolve_models`, `_prepare_chunk_embeddings`, `_build_retriever`, `_evaluate_queries`) unified via `Retriever` `Protocol` (`retrieval/base.py`).
  - **Metrics & Stats:** `Hit Rate@K`, `MAP@K`, `throughput_qps`, `evaluation/stats.py` (bootstrap CI + paired permutation test), and `build_reproducibility_manifest`.
  - **Dashboard & Validation:** Fixed `sys.path` in `app/`, added Overview metric selector, CPU reranker warning, paired stats in Compare, manifest export in Reports, and UTF-8/empty-file checks in `custom.py`.

  - **SciFact Ingestion Fallback:** Preserved Hugging Face Parquet loader (`hf_parquet`) and added pure-Python stdlib BEIR `scifact.zip` JSONL/TSV fallback (`beir_jsonl_zip_fallback`) for Windows environments where `_parquet.pyd` is blocked; verified real `load_scifact('test')` (`5,183` docs, `300` queries, `339` qrels).

## Test Results
- `pytest -q`: **82 passed** (79 v1.1.0 tests + 3 v1.1.1 gap-fix tests).
- `RAGBench-v1.0.0.zip`, `artifacts/ragbench_day1.db`, `artifacts/ragbench.db`, and `reports/scifact_12config_results.json` preserved untouched.

## Known Environment Constraints & Deferred Work
- Windows Application Control blocks `.pyd` files in `pyarrow.dataset`, `pyarrow.parquet`, `faiss`, and `pymupdf` in the Anaconda3 environment.
- Indian Contract Act, 1872 acquisition from India Code deferred (blocked at source SPA/API).
