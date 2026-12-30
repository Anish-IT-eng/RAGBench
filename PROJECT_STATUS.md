# RAGBench Project Status

## Overall Completion Status
**v1.2.0 Release Ready (Experiment Regression Detection Implemented)**

## Completed Milestones
- **v1.0.0 (Day 1–5):** Modular monolith, SciFact loader, 3 chunkers, BM25/Dense/Hybrid RRF/CrossEncoder, 12-config SciFact study (`artifacts/ragbench.db`, `reports/scifact_12config_results.json`), `README.md`, `SCIFACT_BENCHMARK_STUDY.md`, and `RAGBench-v1.0.0.zip` (SHA-256 `30b209dcc9c6fa5ceface20038be964944e0e9bd7c5c08586e7161df5b2f47b3`).
- **v1.1.0 & v1.1.1 Upgrades:**
  - **H2–H4 Hardening:** Passage-level hybrid/rerank retrieval, `HfApi` model revision fallback, atomic `EmbeddingCache`, SQLite WAL + `mark_stale_running_as_failed()`, `Retriever` `Protocol`, `Hit Rate@K`, `MAP@K`, `throughput_qps`, `evaluation/stats.py`, and `build_reproducibility_manifest`.
  - **SciFact Ingestion Fallback:** Preserved Hugging Face Parquet loader (`hf_parquet`) and added pure-Python stdlib BEIR `scifact.zip` JSONL/TSV fallback (`beir_jsonl_zip_fallback`) (`5,183` docs, `300` queries, `339` qrels).
  - **Bundled Sample & Drill-Down:** Added `data/sample/` offline sample, `ragbench.reporting.drilldown`, and `BM25Retriever.estimated_index_size_bytes`.
- **v1.1.2 Upgrades (`RAGBench-v1.1.2.zip`, SHA-256 `ba594977c4faad89141babec361da35f6a5ee5287f360b5a812042eaa5fbfe89`):**
  - **Custom Upload & Retrieval-Only Mode:** Added `validate_and_preview_custom_dataset()`, optional `metadata`/`description`, optional Qrels (`evaluation_mode="retrieval_only"` suppressing quality metrics when gold qrels are absent), and dataset collision checks.
  - **UI & Cloud Readiness:** Upgraded `app/ui.py` and `app/dashboard.py`, added `requirements.txt` (CPU PyTorch), lazy ML imports in `embeddings/local.py` and `retrieval/reranker.py`, and verified clean isolated `venv` install (`176.71s`, `HTTP 200`).

## Test Results
- `python -m pytest -q`: **89 passed in 23.82s** (0 failed, 0 skipped).
- Clean isolated `venv` (`Python 3.13.5`, no `--system-site-packages`): **15 passed in 16.40s** + Streamlit `HTTP 200`.
- `RAGBench-v1.0.0.zip`, `RAGBench-v1.1.0.zip`, `RAGBench-v1.1.1.zip`, `RAGBench-v1.1.2.zip`, `artifacts/ragbench_day1.db`, `artifacts/ragbench.db`, and `reports/scifact_12config_results.json` preserved untouched.

## Known Environment Constraints & Deferred Work
- Windows Application Control blocks `.pyd` files in `pyarrow.dataset`, `pyarrow.parquet`, `faiss`, and `pymupdf` in the Anaconda3 environment.
- Indian Contract Act, 1872 acquisition from India Code deferred (blocked at source SPA/API).
