# Changelog

All notable changes to **RAGBench** are documented in this file.

## [1.2.0] — 2026-12-30

### Added
- **Experiment Regression Detection (`ragbench.evaluation.regression`):**
  - `compare_experiments_for_regression()` and `validate_experiment_compatibility()` comparing baseline vs. candidate `Recall@K`, `MRR`, `nDCG@K`, `Mean Latency (ms)`, and `Index Size (bytes)` with absolute/percentage deltas and configurable `RegressionThresholds` (`Improved`, `Warning`, `Regression`, `Inconclusive`).
  - Per-question regression breakdown (`Improved`, `Degraded`, `Unchanged`), newly retrieved relevant passages, lost relevant passages, and gold passage rank changes.
- **SQLite Persistence & Exports (`sqlite.py`, `export.py`):**
  - Added non-destructive `regression_comparisons` table (`save_regression_comparison`, `get_regression_comparison`, `list_regression_comparisons`).
  - Added `export_regression_csv()` and `export_regression_json()`.
- **Streamlit Regression Analysis Page (`app/pages/7_Regression_Analysis.py`):**
  - Baseline/candidate selectors, threshold controls, metric delta cards, Plotly quality/latency charts, per-question filterable table, passage drill-down, saved comparison loader, and CSV/JSON downloads.
- **Tests:** Added `tests/unit/test_regression_detection.py` and `tests/integration/test_regression_page.py`.

## [1.1.3] — 2026-12-30

### Added
- **JSON Configuration Support & CLI Entrypoints (`config_loader.py`, `cli.py`, `pyproject.toml`):**
  - Added `parse_experiment_config_dict()`, `load_experiment_config_file()`, and `run_from_config_file()` supporting `sample`, `scifact`, and `custom` datasets with full `PipelineConfig` validation and SQLite persistence.
  - Added `[project.scripts]` entrypoints `ragbench` (launch Streamlit dashboard) and `ragbench-run` (execute a JSON config file), plus `configs/sample_bm25.json` and `scripts/run_config.py`.
  - Added 12 unit/CLI tests in `tests/unit/test_config_loader_and_cli.py`.
- **Embedding Model Comparison (`reports/SCIFACT_BENCHMARK_STUDY.md`):**
  - Evaluated `BAAI/bge-small-en-v1.5` (`E13_bge_small_fixed_dense`) on `scifact_test` (`Recall@10=0.8252`, `MRR=0.6668`, `nDCG@10=0.7018`, `Mean Lat=39.50 ms`, `9.725 MB`) and compared against `E04` (`all-MiniLM-L6-v2`).

### Changed
- **Documentation:** Updated `README.md` with the GitHub repository URL, live Streamlit Community Cloud URL, and CLI entrypoint usage; updated `PROJECT_STATUS.md`.

## [1.1.2] — 2026-12-30

### Added
- **Manual Custom Dataset Upload & Retrieval-Only Mode (`custom.py`, `1_Dataset_Manager.py`, `runner.py`):**
  - Added `validate_and_preview_custom_dataset()` and `CustomDatasetValidationResult` with multi-error collection, 5-row corpus/query/qrels previews, optional `description` and `metadata` fields, 50 MB upload guard, and dataset ID collision checks.
  - Made Qrels optional for retrieval-only testing; when gold qrels are absent, `runner.py` suppresses `Recall@K`, `Precision@K`, `MRR`, `nDCG@K`, `Hit Rate@K`, and `MAP@K` and labels runs as `evaluation_mode="retrieval_only"` across Overview, Run Experiments, Compare Experiments, and Query Analysis.
  - Added optional `metadata` field to `Query` in `ragbench.domain.models`.
- **Cloud Deployment Preparation:**
  - Added root `requirements.txt` with CPU-only PyTorch index (`--extra-index-url https://download.pytorch.org/whl/cpu`) and `.` package install for Streamlit Community Cloud.
  - Added resource notices before Dense/Hybrid embedding loading in `2_Pipeline_Configuration.py`, explicit `MemoryError`/download guidance in `3_Run_Experiments.py`, and session-storage notices in `1_Dataset_Manager.py`.
- **Tests:** Added `tests/unit/test_custom_upload_and_retrieval_only.py` (6 tests covering CSV/TSV/JSONL, multi-error validation, fingerprinting, retrieval-only metric suppression, BM25/Dense/Hybrid isolation, and Streamlit `AppTest`).

### Changed
- **Dashboard UI Upgrade (`app/ui.py`, `app/dashboard.py`):**
  - Upgraded to observability-style light workspace (`#F1F5F9`), dark midnight-slate sidebar (`#0B1120` → `#0F172A`), elevated metric cards, hero banner, workflow stepper, and `st.button` + `st.switch_page` Quick Start navigation (fixing `AppTest` `url_pathname` `KeyError`).
  - Fixed `.block-container` `padding-top: 3.75rem !important` so the top header bar is never clipped by Streamlit's toolbar.

## [1.1.1] — 2026-12-30

### Added
- **Bundled Offline Sample Dataset (`data/sample/`):** 10-document, 5-query, 5-qrel synthetic RAG corpus (`corpus.jsonl`, `queries.jsonl`, `qrels.tsv`, `README.md`) with `load_bundled_sample()` and a **Bundled Sample (Offline)** tab in Dataset Manager.
- **Passage-Text Drill-Down (`ragbench.reporting.drilldown`):** `resolve_query_drilldown()` resolving both document-level and passage-level (`chunk_id`) gold and retrieved text, `section`/`page` metadata, and graceful missing-data handling in `app/pages/5_Query_Analysis.py`.
- **Documentation:** Added **Section 19: Troubleshooting** and **Section 20: Uninstallation** to `README.md`.

### Fixed
- **BM25 Index Footprint:** Added `BM25Retriever.estimated_index_size_bytes` (`pickle.dumps` byte length) and `index_size_method` provenance tag in `runner.py` and `4_Compare_Experiments.py` so BM25 runs no longer report `0` bytes.

### Tested
- `pytest -q`: 82 passed (including `test_v1_1_1_fixes.py` covering document/passage drill-down, offline bundled sample BM25, BM25 index footprint, and all 7 Streamlit pages).

## [1.1.0] — 2026-12-27

### Added
- **Scientific Quality & Advanced Metrics:**
  - `hit_rate_at_k` (Success@K), `average_precision_at_k` (`MAP@K`), and `compute_throughput_qps` in `ragbench.evaluation.metrics`.
  - Statistical evaluation module `ragbench.evaluation.stats` (`summarize_distribution`, seeded `bootstrap_confidence_interval`, and `paired_comparison` with bootstrap CI and paired sign-flip permutation p-value).
  - Reproducibility manifest builder `build_reproducibility_manifest` in `ragbench.reporting.manifest`, persisted per run in SQLite `resource_info`.
- **Release & Regression Checks:**
  - `tests/unit/test_release_metadata.py`, `tests/unit/test_advanced_metrics_and_stats.py`, and `tests/unit/test_v1_1_regressions.py`.
- **Dashboard UX Upgrades:**
  - Selectable ranking metric on Overview (`MRR`, `Recall@K`, `nDCG@K`, lowest `Mean Latency`).
  - CPU reranking resource warning on Pipeline Configuration.
  - Paired statistical comparison & reranker indicator on Compare Experiments.
  - Reproducibility Manifest JSON download on Reports & Export.

### Changed
- **Architecture Hardening (v1.1.0):**
  - Refactored `run_experiment` into focused stage helpers (`_resolve_models`, `_prepare_chunk_embeddings`, `_build_retriever`, `_evaluate_queries`) and introduced `Retriever` `Protocol` + `RetrievalOutput` (`ragbench.retrieval.base`).
  - Added full passage-level (`granularity="passage"`) retrieval support to `HybridRRFRetriever.retrieve_chunks` and `runner.py` reranking (`chunk_id` text map).
  - Added `HfApi` commit SHA fallback + offline safety to `LocalTransformerEmbedder.model_revision`.
  - Hardened `EmbeddingCache.save` with `NamedTemporaryFile`, `threading.Lock`, and Windows retry-on-`PermissionError` atomic replace.
  - Enabled SQLite `WAL` mode, `busy_timeout=30000`, `timeout=30.0`, and `SQLiteStore.mark_stale_running_as_failed()` for orphaned run recovery.
  - Extracted `load_scifact_from_dataframes` in `ragbench.ingestion.scifact` for parquet-engine-independent unit testing.
  - Added pure-Python stdlib BEIR `scifact.zip` JSONL/TSV fallback (`load_scifact_from_zip`) when `pd.read_parquet` is unavailable or blocked by Windows Application Control (`_parquet.pyd`), preserving the primary Hugging Face Parquet loader.
- Aligned package version to `1.1.0` in `pyproject.toml` and `ragbench.__version__` (preserving `RAGBench-v1.0.0.zip` and v1.0.0 SQLite data unchanged).
- Extracted shared `select_top_k_indices` and `deduplicate_chunks_to_documents` into `ragbench.retrieval.utils` to eliminate duplication between `BM25Retriever` and `DenseRetriever`.
- Freed temporary `tokenized_corpus` immediately after `BM25Okapi` index construction, reducing retained Python memory to `50.08 MB` (from `82.69 MB` peak) on SciFact.
- Added `HfApi` fallback in `LocalCrossEncoderReranker` for `model_revision` resolution.

### Fixed
- Added `sys.path` root resolution in `app/dashboard.py` and `app/pages/*.py` so `streamlit run app/dashboard.py` resolves `app.state` cleanly.
- Added explicit UTF-8/BOM decoding, empty-file, and CSV/TSV parse error handling in `load_custom_dataset_from_bytes`.

## [1.0.0] — 2026-12-27

### Added
- **Day 1 — Core Foundation & Baseline:**
  - `pyproject.toml`, `.gitignore`, and editable package `ragbench` (`src/ragbench/`).
  - Domain dataclasses (`Document`, `Chunk`, `Query`, `RelevanceJudgment`, `DatasetBundle`, `PipelineConfig`, `ExperimentRun`, `QueryResult`) and `validate_dataset`.
  - SciFact loader (`BeIR/scifact` + `BeIR/scifact-qrels`) via `huggingface_hub` + `pandas` with SHA-256 fingerprinting and strict test-split query filtering (`5,183` docs, `300` queries, `339` qrels).
  - Fixed-size chunker (`words`/`chars`, overlap, deterministic `::chunk_` IDs) and reusable `BM25Retriever` (`rank_bm25`).
  - `Recall@K` and `MRR` metrics, `SQLiteStore` persistence (`datasets`, `experiments`, `query_results`, `run_summaries`), and `scripts/run_day1_baseline.py`.
- **Day 2 — Retrieval Foundations:**
  - Sentence-based chunker (`sentence_chunk_documents`) and section-aware chunker (`section_chunk_documents`).
  - `Precision@K` and graded `nDCG@K` (`dcg_at_k`, `idcg_at_k`, `ndcg_at_k`).
  - `LocalTransformerEmbedder` (`sentence-transformers/all-MiniLM-L6-v2` via `transformers` + `torch`, CPU-first, attention-mask mean pooling + L2 normalization).
  - NumPy exact `DenseRetriever`, `HybridRRFRetriever` (`reciprocal_rank_fusion`), and SHA-256 disk-backed `EmbeddingCache`.
- **Day 3 — Unified Runner & 7-Page Dashboard:**
  - Unified `run_experiment` supporting all chunking × retrieval combinations, stage timings, and cache reuse.
  - Custom `.jsonl`/`.csv`/`.tsv` dataset upload & validation (`load_custom_dataset_from_bytes`).
  - CSV and JSON export utilities (`export_query_results_csv`, `export_experiment_json`, `export_comparison_csv`).
  - 7-page Streamlit dashboard (`app/dashboard.py` + `app/pages/1_Dataset_Manager.py` through `6_Reports_Export.py`).
- **Day 4 — Reranker, 12-Config Benchmark & Reproducibility:**
  - Optional `LocalCrossEncoderReranker` (`cross-encoder/ms-marco-MiniLM-L-6-v2`) with separate reranking latency tracking and pre-rerank preservation.
  - Frozen 12-configuration study matrix (`E01`–`E12`) and `scripts/run_benchmark_study.py`, persisted in `artifacts/ragbench.db` and `reports/scifact_12config_results.json`.
- **Day 5 — Documentation & Release:**
  - Scientific benchmark study (`reports/SCIFACT_BENCHMARK_STUDY.md`), comprehensive `README.md`, `CHANGELOG.md`, clean-install validation, and `RAGBench-v1.0.0.zip`.

### Fixed
- Sentence-splitter regex lookbehinds (`(?<!\bDr\.)` etc.) to prevent false splits on abbreviations and decimals.
- `SQLiteStore._connect` context manager updated to deterministically close SQLite connections on Windows.

### Tested
- `pytest -v`: 58 unit and integration tests passing.
- Streamlit server startup (`200 ok`) and headless `AppTest` rendering across all 7 pages.
- Repeat-run reproducibility verified on `E01`, `E04`, and `E07`.

### Deferred
- Acquisition of the Indian Contract Act, 1872 PDF from India Code (`indiacode.nic.in` redirects to `indiacode.gov.in` SPA HTML and DSpace REST API returned no public PDF bitstreams).
- Optional FAISS (`_swigfaiss`) and PyMuPDF (`_extra`) integrations remain disabled in the current Windows environment due to Application Control DLL policies.
