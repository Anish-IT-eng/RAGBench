# 1. RAGBench — Reproducible RAG Retrieval Evaluation Workbench

**Measure. Compare. Optimize.**

- **Repository:** https://github.com/Anish-IT-eng/RAGBench
- **Live Demo (Streamlit Community Cloud):** https://ragbench-32y79rfxqbmqf6vedmyrd5.streamlit.app/

RAGBench (`v1.2.0`) is an installable, CPU-first Python benchmarking workbench and Streamlit dashboard for evaluating **document retrieval** and **passage retrieval** pipelines in Retrieval-Augmented Generation (RAG) systems. It isolates retrieval quality, ranking metrics, stage-separated latency, index footprint, and reproducibility without conflating retrieval with LLM answer generation.

---

## Table of Contents

- [2. Project Overview](#2-project-overview)
- [3. Problem Statement](#3-problem-statement)
- [4. Research Objectives](#4-research-objectives)
- [5. Key Features](#5-key-features)
- [6. Technology Stack](#6-technology-stack)
- [7. Prerequisites and System Requirements](#7-prerequisites-and-system-requirements)
- [8. Installation and Setup (Windows)](#8-installation-and-setup-windows)
- [9. Quick Start — Run Your First Experiment](#9-quick-start--run-your-first-experiment)
- [10. Dashboard Guide](#10-dashboard-guide)
- [11. Dataset Formats and Custom Dataset Instructions](#11-dataset-formats-and-custom-dataset-instructions)
- [12. Supported Chunking Strategies](#12-supported-chunking-strategies)
- [13. Retrieval Algorithms](#13-retrieval-algorithms)
- [14. Evaluation Metrics](#14-evaluation-metrics)
- [15. Architecture Overview](#15-architecture-overview)
- [16. Architecture Diagram](#16-architecture-diagram)
- [17. Benchmark Results Summary](#17-benchmark-results-summary)
- [18. Research Findings and Limitations](#18-research-findings-and-limitations)
- [19. Reproducibility](#19-reproducibility)
- [20. Troubleshooting](#20-troubleshooting)
- [21. Uninstallation](#21-uninstallation)
- [22. Repository Structure](#22-repository-structure)
- [23. References, Attribution and Licenses](#23-references-attribution-and-licenses)

---

## 2. Project Overview

RAGBench enables AI/ML and information retrieval engineers to load standard benchmarks, a bundled offline sample, or custom datasets; configure chunking and retrieval pipelines; execute reproducible experiments; persist query-level and aggregate results in SQLite; compare configurations visually; inspect retrieved versus gold passages; and export audit-ready CSV/JSON reports.

---

## 3. Problem Statement

Engineering teams building RAG systems often select chunk sizes, embedding models, or fusion parameters by intuition rather than controlled measurement. Changing one parameter can silently degrade recall or spike tail latency. RAGBench provides a reproducible evaluation harness to measure retrieval quality alongside stage-separated latency, index footprint, and cache provenance.

---

## 4. Research Objectives

1. Compare sparse (**BM25**), semantic (**Dense** via `all-MiniLM-L6-v2`), hybrid (**Hybrid RRF**), and two-stage (**Hybrid RRF + Cross-Encoder**) retrieval under controlled conditions.
2. Evaluate `fixed`, `sentence`, and `section`-aware chunking strategies with deterministic chunk IDs and both document-level and passage-level evaluation.
3. Separate chunking time, embedding time, index construction time, steady-state retrieval latency, and reranking latency on CPU-only hardware.

---

## 5. Key Features

- **3 Chunking Strategies:** Fixed-size (words/chars), Sentence-based, and Section-aware (Markdown and structured headings).
- **4 Retrieval Architectures:** BM25 (`rank-bm25`), Exact Dense (`NumPy` `float32` dot-product), Hybrid RRF, and optional Cross-Encoder reranking (`transformers` + `torch`).
- **Evaluation & Statistics:** `Recall@K`, `Precision@K`, `MRR`, graded `nDCG@K`, `Hit Rate@K`, `MAP@K`, throughput (`QPS`), bootstrap confidence intervals, and paired permutation comparisons.
- **Disk-Backed Embedding Cache:** SHA-256 keyed `.npy` + `.meta.json` cache covering dataset fingerprint, chunking parameters, model ID/revision, normalization, and max token length.
- **Transactional SQLite Persistence:** WAL-mode SQLite storing datasets, full configs, experiment status (`completed`/`failed`), query-level rankings/scores, and reproducibility manifests.
- **Bundled Offline Sample & Custom Upload:** 10-document offline sample dataset (`data/sample/`) plus custom `.jsonl`/`.csv`/`.tsv` ingestion and validation.
- **7-Page Streamlit Dashboard:** Overview, Dataset Manager, Pipeline Configuration, Run Experiments, Compare Experiments, Question Analysis, and Reports & Export.

---

## 6. Technology Stack

| Component | Technology |
|---|---|
| Language | Python `>=3.11` (verified on `3.13.5`) |
| Dashboard | Streamlit (`>=1.35.0`), Plotly (`>=5.18.0`) |
| Data & Numerics | Pandas (`>=2.0.0`), NumPy (`>=1.26.0`) |
| Sparse Retrieval | `rank-bm25` (`>=0.2.2`) |
| Dense & Cross-Encoder | PyTorch (`>=2.0.0`, CPU), Hugging Face `transformers` (`>=4.40.0`) |
| Dataset Hub | `huggingface-hub` (`>=0.20.0`) + stdlib JSONL/TSV fallback |
| Storage & Testing | SQLite (WAL mode), Pytest (`>=8.0.0`) |

---

## 7. Prerequisites and System Requirements

- **OS:** Windows 10/11 (CPU-only supported; Linux compatible)
- **Python:** `>=3.11` (verified on Python `3.13.5`)
- **Memory:** ~2 GB free RAM recommended for local transformer inference (`all-MiniLM-L6-v2` + `ms-marco-MiniLM-L-6-v2`)
- **Network:** Required only on first run if downloading `BeIR/scifact` (~4.5 MB) or Hugging Face models (~90 MB each); the bundled sample + BM25 workflow runs **100% offline**.

---

## 8. Installation and Setup (Windows)

1. **Download or clone the repository** and extract if using a release archive (`RAGBench-v1.1.3.zip`):
   ```powershell
   git clone https://github.com/Anish-IT-eng/RAGBench.git
   cd RAGBench
   ```
2. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
3. **Install RAGBench and dependencies (`pyproject.toml` or `requirements.txt`):**
   ```powershell
   pip install -e ".[dev]"
   ```
   *(Or install runtime dependencies with CPU-only PyTorch via `requirements.txt`:)*
   ```powershell
   pip install -r requirements.txt
   ```
   *(If running inside an existing Anaconda environment where dependencies are already installed, use:)*
   ```powershell
   pip install -e . --no-deps --no-build-isolation
   ```
4. **Verify installation:**
   ```powershell
   python -c "import ragbench; print(ragbench.__version__)"
   pytest -q
   ```

### Streamlit Community Cloud Deployment

- **Live URL:** https://ragbench-32y79rfxqbmqf6vedmyrd5.streamlit.app/
- **Prerequisites:** Python `>=3.11`, root `requirements.txt` (includes CPU-only PyTorch index `--extra-index-url https://download.pytorch.org/whl/cpu` and `.`), and `.streamlit/config.toml`.
- **Entrypoint:** `app/dashboard.py`
- **Cloud Resource & Persistence Limitations:**
  - The app starts without loading embedding or reranking models. **Bundled Sample (Offline) + BM25** runs reliably within free-tier (~1 GB RAM) limits.
  - **Dense**, **Hybrid RRF**, and **Cross-Encoder Reranker** load local Hugging Face models (`~90 MB` download each on first use) and can exceed free-tier cloud RAM.
  - Uploaded custom datasets live in `st.session_state` (ephemeral across browser refreshes/restarts), and container SQLite files reset when the cloud instance sleeps or redeploys.

---

## 9. Quick Start — Run Your First Experiment

Follow this verified offline workflow (~5 seconds, no internet or model download required):

1. **Launch the Streamlit dashboard:**
   ```powershell
   streamlit run app/dashboard.py
   ```
   Open `http://localhost:8501` in your browser.
2. Open **Dataset Manager** → **Bundled Sample (Offline)** tab → click **Load Bundled Sample** (`10` documents, `5` queries, `5` qrels).
3. Open **Pipeline Configuration**:
   - **Chunking Strategy:** `fixed` (`chunk_size=256`, `chunk_overlap=32`)
   - **Retrieval Strategy:** `bm25` (`top_k=10`)
   - Click **Validate & Save Configuration**.
4. Open **Run Experiments** → click **Run Experiment** and inspect the stage timings and `Recall@10` / `MRR` cards.
5. Open **Compare Experiments** to compare multiple runs side by side with Plotly charts.
6. Open **Query Analysis** to inspect gold versus retrieved passage text, ranks, and missed items.
7. Open **Reports Export** to download query-level CSV, experiment summary JSON, or reproducibility manifest JSON.

**CLI Entrypoints & Config Runner (optional):**
```powershell
ragbench
ragbench-run --config configs/sample_bm25.json
python scripts/run_day1_baseline.py
python scripts/run_benchmark_study.py
```

---

## 10. Dashboard Guide

| Page | Purpose |
|---|---|
| **Overview** (`app/dashboard.py`) | Dataset/run counts, completed vs. failed runs, latest run, and best configuration ranked by `MRR`, `Recall@K`, `nDCG@K`, or lowest `Mean Latency`. |
| **Dataset Manager** | Load **Bundled Sample (Offline)**, **BEIR SciFact Benchmark** (`test`/`train`), or upload custom `.jsonl`/`.csv`/`.tsv` files with validation. |
| **Pipeline Configuration** | Configure chunking, retrieval (`bm25`, `dense`, `hybrid`), RRF parameters, and optional Cross-Encoder reranking with CPU warnings. |
| **Run Experiments** | Pre-run validation, duplicate-run guard, live progress bar, explicit error reporting, and stage-level timing cards. |
| **Compare Experiments** | Dataset-scoped side-by-side table, Plotly quality/latency/build/footprint charts, and paired statistical comparison for 2 selected runs. |
| **Question Analysis** | Full gold and retrieved passage/document text, `document_id`/`chunk_id`/`section`/`page` metadata, RRF component breakdown, and missed gold items. |
| **Reports Export** | Download Query-Level Results (CSV), Config & Summary (JSON), Reproducibility Manifest (JSON), and Comparison Results (CSV). |
| **Regression Analysis** | Compare a baseline vs. candidate run with compatibility checks, configurable thresholds (`Improved` / `Warning` / `Regression` / `Inconclusive`), per-question deltas, SQLite persistence, and CSV/JSON export. |

---

## 11. Dataset Formats and Custom Dataset Instructions

Upload custom datasets directly in **Dataset Manager → Upload Custom Dataset** without editing code. Supported formats: `.jsonl`, `.csv`, `.tsv` (UTF-8 encoded, up to 50 MB per file).

| File | Required Fields | Optional Fields |
|---|---|---|
| **Corpus (Required)** | `document_id` (or `_id`/`id`), `text` (non-empty) | `title`, `source`, `metadata` |
| **Queries (Required)** | `query_id` (or `_id`/`id`), `question` (or `text`, non-empty) | `metadata` |
| **Qrels (Optional)** | `query_id` (or `query-id`), `relevant_id` (or `corpus-id`/`document_id`), `score` (or `relevance_score`, `>= 0`) | — |

- **Validation & Preview:** Click **Validate & Preview Dataset** to inspect document/query/qrel counts, actionable validation errors (duplicates, missing fields, empty text, unknown qrel IDs, negative scores), and 5-row previews before clicking **Import Dataset**.
- **Optional Qrels & Retrieval-Only Mode:** If no Qrels file is uploaded, the dataset runs in **Retrieval-Only Mode**—`Recall@K`, `Precision@K`, `MRR`, `nDCG@K`, `Hit Rate@K`, and `MAP@K` are suppressed, and only latency, throughput, and retrieved rankings/passages are recorded.
- **Persistence Limitation:** Uploaded custom corpus and query records live in the active Streamlit session (`st.session_state["datasets"]`), while dataset fingerprints, experiment configs, metrics, and retrieved IDs are persisted to SQLite (`artifacts/ragbench.db`). Reloading a fresh browser session requires re-uploading custom files to inspect passage text in **Question Analysis**.

---

## 12. Supported Chunking Strategies

| Strategy | Behavior | Deterministic Chunk ID |
|---|---|---|
| `fixed` | Sliding word or character windows (`chunk_size`, `chunk_overlap`). | `{doc_id}::chunk_{idx:04d}` |
| `sentence` | Abbreviation- and decimal-aware regex sentence splitter grouping complete sentences up to `chunk_size` words with `overlap_sentences` carry-over and word-window fallback. | `{doc_id}::sent_{idx:04d}` |
| `section` | Detects Markdown (`#`–`######`) and structured/legal headings (`CHAPTER`, `Section`, `1.2 Title`), preserves `heading_path`, skips empty sections, and falls back to single-section handling when no headings exist. | `{doc_id}::sec_{idx:04d}` |

---

## 13. Retrieval Algorithms

- **BM25 (`BM25Retriever`):** `BM25Okapi` with lowercase `\w+` tokenization; chunk hits are aggregated to unique `document_id`s by max chunk score for document-level evaluation, or returned directly as `chunk_id`s for passage-level evaluation. Index footprint is estimated via `pickle.dumps` byte length (`bm25_pickle_bytes_estimate`).
- **Dense (`DenseRetriever`):** `sentence-transformers/all-MiniLM-L6-v2` via `transformers` + `torch` (attention-mask mean pooling + L2 normalization, `384`-dim `float32`) paired with exact `NumPy` dot-product similarity (`dense_float32_matrix_nbytes`). FAISS is **not** required.
- **Hybrid RRF (`HybridRRFRetriever`):** Rank-only Reciprocal Rank Fusion $\text{RRF}(d) = \sum_r \frac{1}{k_{\text{rrf}} + \text{rank}_r(d)}$ ($k_{\text{rrf}} = 60$, candidate depth `50`) with deterministic tie-breaking and preserved BM25/Dense ranks and scores.
- **Optional Cross-Encoder (`LocalCrossEncoderReranker`):** `cross-encoder/ms-marco-MiniLM-L-6-v2` scoring top-`20` candidates as `(query, text)` pairs with separate reranking latency tracking.

---

## 14. Evaluation Metrics

| Metric | Definition |
|---|---|
| **Recall@K** | $\|R_K \cap G\| / \|G\|$ (binary relevance, deduplicated ranks). |
| **Precision@K** | $\|R_K \cap G\| / K$ (denominator is always $K$, including for short result lists). |
| **MRR** | Mean reciprocal rank $1/\text{rank}_1$ of the first relevant item in $R_K$. |
| **nDCG@K** | $\text{DCG}@K / \text{IDCG}@K$ with exponential gain $(2^{\text{rel}_i} - 1) / \log_2(i + 1)$ for graded relevance. |
| **Hit Rate@K / MAP@K** | Binary success in top-K (`Hit Rate@K`) and Mean Average Precision normalized by $\min(\|G\|, K)$ (`MAP@K`). |
| **Latency & Throughput** | Stage-separated build, retrieval, and rerank timings; mean, median, P95 latency (`ms`), and `QPS`. |

---

## 15. Architecture Overview

RAGBench is a **modular monolith** under `src/ragbench/` with strict separation between presentation (`app/`), orchestration (`experiments/runner.py`), domain models & validation (`domain/`), chunking/embeddings/retrieval (`chunking/`, `embeddings/`, `retrieval/`), caching/storage (`caching/`, `storage/`), and reporting (`reporting/`). `src/ragbench/` has zero Streamlit imports and zero circular dependencies.

---

## 16. Architecture Diagram

```mermaid
flowchart TD
    UI["Streamlit Dashboard (app/dashboard.py + 6 pages)"] --> APP["Unified Experiment Runner (experiments/runner.py)"]
    APP --> VAL["Domain & Validation (domain/models.py, validation.py)"]
    APP --> ING["Ingestion (scifact.py, custom.py, sample.py)"]
    APP --> CHK["Chunking (fixed.py, sentence.py, section.py)"]
    CHK --> EMB["LocalTransformerEmbedder (embeddings/local.py)"]
    EMB --> CACHE["EmbeddingCache (caching/cache.py)"]
    APP --> RET["Retriever Protocol (retrieval/base.py)"]
    CHK --> BM25["BM25Retriever"]
    EMB --> DENSE["DenseRetriever (NumPy float32)"]
    BM25 --> HYB["HybridRRFRetriever"]
    DENSE --> HYB
    BM25 --> RET
    DENSE --> RET
    HYB --> RET
    RET --> RR["Optional Cross-Encoder Reranker (reranker.py)"]
    RR --> EVAL["Evaluation & Stats (metrics.py, stats.py)"]
    RET --> EVAL
    EVAL --> DB["SQLiteStore WAL (storage/sqlite.py)"]
    DB --> EXP["Exports & Drill-Down (export.py, manifest.py, drilldown.py)"]
```

---

## 17. Benchmark Results Summary

Evaluated on **BEIR SciFact** (`test` split: `5,183` docs, `300` queries, `339` qrels, `top_k=10`, `seed=42`, CPU-only i7-1360P). Full analysis in [SCIFACT_BENCHMARK_STUDY.md](reports/SCIFACT_BENCHMARK_STUDY.md).

| ID | Configuration | Recall@10 | Precision@10 | MRR | nDCG@10 | Mean Lat (ms) | P95 Lat (ms) |
|---|---|---|---|---|---|---|---|
| E01 | Fixed + BM25 | 0.7640 | 0.0840 | 0.6195 | 0.6495 | 52.32 | 97.67 |
| E02 | Sentence + BM25 | 0.7707 | 0.0847 | 0.6121 | 0.6465 | 44.53 | 81.96 |
| E03 | Section + BM25 | 0.7740 | 0.0850 | 0.6176 | 0.6503 | 43.66 | 80.09 |
| E04 | Fixed + Dense | 0.7943 | 0.0890 | 0.6065 | 0.6500 | 29.46 | 41.32 |
| E05 | Sentence + Dense | 0.8023 | 0.0907 | 0.6049 | 0.6493 | **27.83** | **39.50** |
| E06 | Section + Dense | 0.7977 | 0.0893 | 0.6129 | 0.6545 | 44.30 | 51.64 |
| E07 | Fixed + Hybrid RRF | 0.8184 | 0.0907 | **0.6574** | **0.6923** | 122.28 | 178.17 |
| E08 | Sentence + Hybrid RRF | 0.8206 | 0.0917 | 0.6522 | 0.6903 | 124.16 | 194.43 |
| E09 | Section + Hybrid RRF | 0.8251 | 0.0913 | 0.6506 | 0.6898 | 109.53 | 174.12 |
| E10 | Fixed + Hybrid RRF + Reranker | 0.8247 | 0.0923 | 0.6524 | 0.6875 | 825.95 | 963.57 |
| E11 | Sentence + Hybrid RRF + Reranker | 0.8297 | **0.0930** | 0.6541 | 0.6904 | 875.81 | 972.30 |
| E12 | Section + Hybrid RRF + Reranker | **0.8314** | **0.0930** | 0.6546 | 0.6908 | 693.27 | 1254.60 |

---

## 18. Research Findings and Limitations

- **Key Findings:**
  - **Best `MRR` (`0.6574`) & `nDCG@10` (`0.6923`):** `E07` (`Fixed + Hybrid RRF`) provides the strongest quality/latency trade-off (`122.28 ms` mean).
  - **Highest `Recall@10` (`0.8314`):** `E12` (`Section + Hybrid RRF + Reranker`), at `693.27 ms` mean (`1254.60 ms` P95) due to CPU Cross-Encoder scoring.
  - **Lowest Latency (`27.83 ms` mean, `39.50 ms` P95):** `E05` (`Sentence + Dense`) with `0.8023` Recall@10.
  - **Embedding Cache Impact:** Cold CPU embedding took `251.57–431.71 s` (`E04`–`E06`); cached runs (`E07`–`E12`) dropped build time to `4.51–16.25 s`.
- **Limitations:**
  - Evaluated on a single primary benchmark (`BeIR/scifact` short abstracts) on CPU-only hardware.
  - Indian Contract Act, 1872 acquisition from India Code was deferred due to SPA/REST API restrictions and is not integrated.
  - **SciFact Loading & Windows Limitation:** `load_scifact()` uses Hugging Face Parquet files (`BeIR/scifact`) as primary, and automatically falls back to a pure-Python stdlib BEIR `scifact.zip` JSONL/TSV loader when Windows Application Control blocks `pyarrow/_parquet.pyd`.

---

## 19. Reproducibility

- Repeat-run determinism was explicitly verified on `E01` (BM25), `E04` (Dense), and `E07` (Hybrid RRF): **100% identical** retrieved document IDs, rankings, and quality metrics across runs (query latency varies naturally across runs).
- Every `v1.1.0+` run persists a `reproducibility_manifest` in SQLite containing dataset fingerprint, split, full config, model IDs/revisions, seed, software versions, and hardware info.

---

## 20. Troubleshooting

- **Windows Application Control blocks `.pyd` DLLs (`pyarrow.dataset`, `pyarrow._parquet`, `faiss`, `pymupdf`):**
  - RAGBench avoids `datasets`, `sentence-transformers`, `faiss`, and `pymupdf` at runtime, using `transformers` + `torch` + `NumPy`.
  - When `pyarrow._parquet.pyd` is blocked, `load_scifact()` automatically falls back to the stdlib BEIR `scifact.zip` JSONL/TSV loader.
- **Hugging Face model download or offline cache issues:**
  - Models (`all-MiniLM-L6-v2`, `ms-marco-MiniLM-L-6-v2`) cache in `~/.cache/huggingface/hub`. Ensure internet on first download; if offline afterward, embedder/reranker revision resolution falls back safely.
- **Slow SciFact fallback download (`scifact.zip`):**
  - TU Darmstadt's BEIR host can take ~3–5 minutes for `2.8 MB` on cold download. Once cached in `~/.cache/ragbench/scifact.zip`, subsequent loads are instantaneous. For quick offline testing, use **Bundled Sample (Offline)** in **Dataset Manager**.
- **Streamlit port `8501` already in use:**
  ```powershell
  streamlit run app/dashboard.py --server.port 8502
  ```
- **Insufficient RAM during local model loading (CPU systems):**
  - Avoid running Dense + Cross-Encoder simultaneously on `<2 GB` free RAM, or reduce `batch_size` (`16`) and `rerank_candidates` (`10`).
- **Editable install in an existing Anaconda environment:**
  ```powershell
  pip install -e . --no-deps --no-build-isolation
  ```

---

## 21. Uninstallation

1. **Stop the Streamlit server:** Press `Ctrl+C` in the terminal running `streamlit run app/dashboard.py`.
2. **Uninstall the `ragbench` package:**
   ```powershell
   pip uninstall -y ragbench
   ```
3. **Remove the virtual environment (if created):**
   ```powershell
   deactivate
   Remove-Item -Recurse -Force .venv
   ```
4. **Optionally remove local artifacts and caches:**
   > **Warning:** `~/.cache/huggingface/hub` may be shared with other Hugging Face or PyTorch applications on your machine. Only delete it if you no longer need those cached models elsewhere.
   ```powershell
   Remove-Item -Recurse -Force artifacts, .pytest_cache
   Remove-Item -Recurse -Force "$env:USERPROFILE\.cache\ragbench"
   ```

---

## 22. Repository Structure

```text
RAGBench/
├── app/
│   ├── dashboard.py
│   ├── state.py
│   ├── ui.py
│   └── pages/ (1_Dataset_Manager.py .. 7_Regression_Analysis.py)
├── configs/
│   └── sample_bm25.json
├── src/ragbench/
│   ├── caching/
│   ├── chunking/
│   ├── domain/
│   ├── embeddings/
│   ├── evaluation/
│   ├── experiments/
│   ├── ingestion/
│   ├── reporting/
│   ├── retrieval/
│   └── storage/
├── data/
│   └── sample/ (10-doc offline sample corpus, queries, qrels)
├── scripts/
│   ├── run_day1_baseline.py
│   └── run_benchmark_study.py
├── reports/
│   ├── SCIFACT_BENCHMARK_STUDY.md
│   └── scifact_12config_results.json
├── tests/
│   ├── unit/
│   └── integration/
├── pyproject.toml
├── requirements.txt
├── README.md
├── CHANGELOG.md
└── PROJECT_STATUS.md
```

---

## 23. References, Attribution and Licenses

- **Dataset Attribution:** `BeIR/scifact` and `BeIR/scifact-qrels` (Wadden et al., 2020; Thakur et al., 2021) — licensed under `cc-by-sa-4.0`.
- **Bundled Sample (`data/sample/`):** Original 10-document synthetic sample authored for RAGBench offline verification.
- **Models:** `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0), `cross-encoder/ms-marco-MiniLM-L-6-v2` (Apache-2.0).
- **Method Reference:** Cormack et al. (2009), *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods*.
