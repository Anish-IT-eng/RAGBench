# RAGBench — Reproducible RAG Retrieval Evaluation Workbench

**Measure. Compare. Optimize.**

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)](https://streamlit.io/)
[![Version](https://img.shields.io/badge/Version-v1.2.0-green)](https://github.com/Anish-IT-eng/RAGBench)
[![License](https://img.shields.io/badge/License-See%20Repository-lightgrey)](https://github.com/Anish-IT-eng/RAGBench)

**GitHub Repository:** https://github.com/Anish-IT-eng/RAGBench

**Live Demo:** https://ragbench-32y79rfxqbmqf6vedmyrd5.streamlit.app/

---

# 1. Installation and Running

Follow these instructions to download, install, and run RAGBench locally.

## 1.1 Download the Project

Choose either method.

### Method 1: Download from GitHub

1. Open the [RAGBench GitHub Repository](https://github.com/Anish-IT-eng/RAGBench).
2. Click the green **Code** button.
3. Select **Download ZIP**.
4. Extract the downloaded ZIP file.
5. Open the extracted project folder in Visual Studio Code.

**Direct Download:** [Download RAGBench ZIP](https://github.com/Anish-IT-eng/RAGBench/archive/refs/heads/main.zip)

### Method 2: Download from Google Drive

1. Open the Google Drive link.
2. Click **Download**.
3. Extract the downloaded ZIP file.
4. Open the extracted project folder in Visual Studio Code.

**Direct Download:** [Download RAGBench from Google Drive](YOUR_GOOGLE_DRIVE_LINK_HERE)

> Replace the Google Drive placeholder with your actual shareable download link before publishing this README.

### Alternative: Clone Using Git

```bash
git clone https://github.com/Anish-IT-eng/RAGBench.git
cd RAGBench
```

## 1.2 Create a Virtual Environment

Open the project folder in VS Code and launch the terminal.

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

## 1.3 Install Dependencies

Install RAGBench with development dependencies:

```bash
pip install -e ".[dev]"
```

Alternatively, install dependencies from the requirements file:

```bash
pip install -r requirements.txt
```

## 1.4 Verify Installation

Check the installed package version:

```bash
python -c "import ragbench; print(ragbench.__version__)"
```

Run the test suite:

```bash
pytest -q
```

## 1.5 Launch the Dashboard

Run the following command:

```bash
streamlit run app/dashboard.py
```

Open the application in your browser:

**http://localhost:8501**

The RAGBench dashboard should now be accessible.

## 1.6 Run Your First Experiment

Follow these steps after opening the dashboard.

1. Navigate to **Dataset Manager**.
2. Select **Bundled Sample (Offline)**.
3. Click **Load Bundled Sample**.
4. Navigate to **Pipeline Configuration**.
5. Select `fixed` as the chunking strategy.
6. Set `chunk_size = 256`.
7. Set `chunk_overlap = 32`.
8. Select `bm25` as the retrieval algorithm.
9. Set `top_k = 10`.
10. Click **Validate & Save Configuration**.
11. Navigate to **Run Experiments**.
12. Click **Run Experiment**.

Once the experiment finishes, inspect the evaluation metrics and retrieved passages.

You can also explore experiment comparisons, question-level analysis, regression detection, and reports.

## 1.7 Stop the Application

Press the following keyboard shortcut in the terminal:

```text
Ctrl + C
```

**Installation Notes:**

- The bundled sample dataset and BM25 retrieval support offline execution.
- Dense retrieval and Cross-Encoder models may need to be downloaded during their first use.
- Keep the virtual environment activated when running the application.
- If PowerShell blocks activation, use an appropriate terminal or configure the execution policy for your environment.

---

# 2. Project Overview

RAGBench is an installable, CPU-first Python benchmarking workbench designed to evaluate, compare, and optimize document and passage retrieval pipelines in Retrieval-Augmented Generation (RAG) systems.

It provides a reproducible environment for testing different document chunking strategies, embedding models, retrieval algorithms, and reranking techniques.

The platform includes a Streamlit dashboard for configuring experiments, running benchmarks, analyzing retrieval quality, comparing results, and exporting reports.

Unlike end-to-end RAG evaluation systems that evaluate generated answers, RAGBench focuses specifically on the **retrieval stage**. This makes it possible to measure retrieval performance independently of the language model.

### Key Objectives

- Evaluate different document chunking strategies.
- Compare sparse, dense, and hybrid retrieval approaches.
- Measure retrieval quality using standard information retrieval metrics.
- Analyze latency and computational performance.
- Maintain reproducible experiment records.
- Identify performance regressions between experiments.
- Export evaluation results for further analysis.

---

# 3. Problem Statement

Retrieval quality is a critical component of Retrieval-Augmented Generation systems.

However, selecting an effective retrieval pipeline is challenging because different chunking strategies, embedding models, and retrieval algorithms can produce different results.

Common challenges include:

- Difficulty comparing retrieval configurations under identical conditions.
- Inconsistent evaluation datasets and experiment settings.
- Lack of detailed query-level retrieval analysis.
- Trade-offs between retrieval quality, latency, and computational cost.
- Difficulty identifying performance regressions after configuration changes.
- Limited reproducibility of benchmarking experiments.

RAGBench addresses these challenges through a configurable and reproducible retrieval evaluation workbench.

---

# 4. Research Objectives

The project focuses on the following research objectives:

1. Compare fixed-size, sentence-based, and section-aware chunking.
2. Evaluate BM25, Dense, and Hybrid RRF retrieval.
3. Investigate the impact of Cross-Encoder reranking.
4. Measure retrieval effectiveness using standard IR metrics.
5. Analyze retrieval latency and query throughput.
6. Compare experiment results using statistical analysis.
7. Detect regressions between historical experiment runs.
8. Maintain reproducible experiment configurations and results.

---

# 5. Key Features

## 5.1 Dataset Management

- Bundled offline sample dataset.
- Support for custom corpus and query datasets.
- Optional relevance judgments (qrels).
- JSONL, CSV, and TSV dataset formats.
- Dataset validation and duplicate detection.
- Retrieval-only evaluation when qrels are unavailable.

## 5.2 Configurable Chunking

Three chunking strategies are supported:

- Fixed-size chunking.
- Sentence-based chunking.
- Section-aware chunking.

Users can configure chunk size and overlap where applicable.

## 5.3 Multiple Retrieval Algorithms

- BM25 sparse retrieval.
- Dense vector retrieval.
- Hybrid retrieval using Reciprocal Rank Fusion (RRF).
- Optional Cross-Encoder reranking.

## 5.4 Evaluation Metrics

RAGBench evaluates retrieval quality using:

- Recall@K
- Precision@K
- Mean Reciprocal Rank (MRR)
- Normalized Discounted Cumulative Gain (nDCG@K)
- Hit Rate@K
- Mean Average Precision (MAP@K)

Performance analysis includes:

- Mean latency.
- Median latency.
- P95 latency.
- Queries per second (QPS).
- Bootstrap confidence intervals.
- Paired permutation comparisons.

## 5.5 Experiment Management

- Reproducible experiment configurations.
- Persistent SQLite experiment history.
- Experiment comparison.
- Query-level retrieval inspection.
- Historical experiment tracking.
- Regression detection.

## 5.6 Reporting and Export

- CSV export.
- JSON export.
- Retrieval ranking inspection.
- Performance comparisons.
- Experiment reports.

---

# 6. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Dashboard | Streamlit |
| Data Processing | Pandas, NumPy |
| Sparse Retrieval | rank-bm25 |
| Dense Retrieval | Transformers, PyTorch |
| Embedding Model | all-MiniLM-L6-v2 |
| Reranking | Cross-Encoder |
| Visualization | Plotly |
| Database | SQLite |
| Testing | Pytest |
| Caching | NumPy, SHA-256 |
| Statistical Analysis | NumPy, SciPy-based statistical methods where implemented |

---

# 7. Dashboard Modules

RAGBench provides the following dashboard modules.

## 7.1 Overview

Provides a summary of benchmark experiments, datasets, and retrieval performance.

## 7.2 Dataset Manager

Allows users to load the bundled sample dataset or upload custom datasets.

## 7.3 Pipeline Configuration

Provides configuration options for:

- Chunking strategy.
- Chunk size.
- Chunk overlap.
- Embedding configuration.
- Retrieval algorithm.
- Top-K retrieval depth.
- Reranking options.

## 7.4 Run Experiments

Executes configured retrieval experiments and stores the results.

## 7.5 Compare Experiments

Compares multiple experiment configurations using retrieval metrics and latency.

## 7.6 Question Analysis

Allows inspection of individual queries, relevant documents, retrieved results, and missed relevant documents.

## 7.7 Reports and Export

Provides experiment reports and export options.

## 7.8 Regression Analysis

Introduced in v1.2.0, this module helps identify performance regressions by comparing historical experiments.

---

# 8. Dataset Formats

RAGBench supports custom datasets in JSONL, CSV, and TSV formats.

## 8.1 Corpus Dataset

The corpus contains documents or passages used for retrieval.

Required fields:

| Field | Description |
|---|---|
| document_id | Unique document identifier |
| text | Document content |

Optional fields include title, source, and metadata.

Example:

```json
{"document_id":"doc_001","text":"Machine learning is a field of artificial intelligence.","title":"Introduction to ML"}
{"document_id":"doc_002","text":"Retrieval systems search relevant information from a collection.","title":"Information Retrieval"}
```

## 8.2 Query Dataset

The query dataset contains user questions or search queries.

Required fields:

| Field | Description |
|---|---|
| query_id | Unique query identifier |
| question | Query text |

Example:

```json
{"query_id":"q_001","question":"What is machine learning?"}
{"query_id":"q_002","question":"How does information retrieval work?"}
```

## 8.3 Relevance Judgments (Qrels)

Qrels define which documents are relevant to each query.

Required fields:

| Field | Description |
|---|---|
| query_id | Query identifier |
| relevant_id | Relevant document identifier |
| score | Relevance grade (non-negative) |

Example:

```json
{"query_id":"q_001","relevant_id":"doc_001","score":2}
{"query_id":"q_002","relevant_id":"doc_002","score":1}
```

Qrels are optional. Without qrels, RAGBench can run retrieval-only experiments, but relevance-based evaluation metrics are suppressed.

### Dataset Validation

The ingestion process checks for:

- Duplicate identifiers.
- Missing required fields.
- Empty document or query content.
- Unknown document references in qrels.
- Invalid or negative relevance scores.

The custom upload size limit is 50 MB.

---

# 9. Chunking Strategies

RAGBench supports three document chunking approaches.

## 9.1 Fixed-Size Chunking

Splits documents into chunks based on a configured size.

Features:

- Word-based or character-based chunking.
- Configurable chunk size.
- Configurable overlap.

## 9.2 Sentence-Based Chunking

Splits documents using sentence boundaries.

This approach aims to preserve sentence-level context and reduce unnecessary sentence fragmentation.

## 9.3 Section-Aware Chunking

Uses document structure to identify sections.

Features include:

- Markdown heading detection.
- Structured heading detection.
- Section-based document segmentation.
- Fallback behavior for documents without recognized headings.

### Deterministic Chunk IDs

Generated chunks use deterministic identifiers, such as:

```text
doc_001::chunk_0001
doc_001::chunk_0002
```

This helps maintain consistent document and chunk references across experiments.

---

# 10. Retrieval Architecture

RAGBench supports multiple retrieval approaches.

## 10.1 BM25 Retrieval

BM25 is a sparse lexical retrieval algorithm based on term frequency and inverse document frequency.

Implementation uses `rank-bm25`.

Tokenization uses lowercase word tokens.

When chunk-level results are evaluated at document level, the maximum chunk score is used for document aggregation.

## 10.2 Dense Retrieval

Dense retrieval converts text into numerical vector representations.

The default embedding model is:

```text
all-MiniLM-L6-v2
```

Implementation characteristics:

- Transformer-based embeddings.
- Mean pooling.
- L2 normalization.
- NumPy float32 dot-product similarity.
- Exact similarity search.

No FAISS dependency is required for the exact NumPy retrieval implementation.

## 10.3 Hybrid Retrieval

Hybrid retrieval combines BM25 and dense retrieval using Reciprocal Rank Fusion.

RRF formula:

\[
RRF(d)=\sum_{r \in R}\frac{1}{k_{rrf}+rank_r(d)}
\]

Where:

- \(d\) represents a document.
- \(R\) represents the ranking lists.
- \(rank_r(d)\) represents the document rank in ranking list \(r\).
- \(k_{rrf}\) is the RRF constant.

The configured default is:

```text
k_rrf = 60
```

Candidate depth:

```text
50
```

## 10.4 Cross-Encoder Reranking

Cross-Encoder reranking reorders retrieved candidates based on query-document relevance.

The configured model is:

```text
cross-encoder/ms-marco-MiniLM-L-6-v2
```

The reranker processes the top 20 candidates in the described benchmark configuration.

---

# 11. Evaluation Metrics

RAGBench evaluates retrieval quality using standard information retrieval metrics.

| Metric | Description |
|---|---|
| Recall@K | Proportion of relevant documents retrieved within the top K |
| Precision@K | Proportion of the top K retrieved documents that are relevant |
| MRR | Reciprocal rank of the first relevant result, averaged across queries |
| nDCG@K | Ranking quality with graded relevance and position-based discounting |
| Hit Rate@K | Proportion of queries with at least one relevant result in the top K |
| MAP@K | Mean average precision across evaluated queries |

### Performance Metrics

| Metric | Description |
|---|---|
| Mean Latency | Average retrieval time |
| Median Latency | Middle retrieval-time observation |
| P95 Latency | 95th percentile retrieval latency |
| QPS | Queries processed per second |

### Statistical Analysis

RAGBench also supports:

- Bootstrap confidence intervals.
- Paired permutation comparisons.
- Experiment-level performance comparisons.

---

# 12. System Architecture

RAGBench uses a modular architecture that separates the dashboard from the core benchmarking logic.

### Main Components

1. **Presentation Layer:** Streamlit dashboard and pages.
2. **Experiment Runner:** Coordinates experiment execution.
3. **Domain Layer:** Core experiment and configuration structures.
4. **Ingestion Layer:** Loads and validates datasets.
5. **Chunking Layer:** Generates document chunks.
6. **Embedding Layer:** Generates and caches vector embeddings.
7. **Retrieval Layer:** Executes BM25, Dense, and Hybrid retrieval.
8. **Reranking Layer:** Performs Cross-Encoder reranking.
9. **Evaluation Layer:** Computes retrieval metrics and statistical analysis.
10. **Storage Layer:** Persists experiments and rankings in SQLite.
11. **Reporting Layer:** Generates exports and experiment reports.

The core `src/ragbench/` package is designed to operate independently of Streamlit.

---

# 13. Caching and Persistence

## 13.1 Embedding Cache

RAGBench uses a disk-based embedding cache.

Features:

- SHA-256-based cache keys.
- NumPy `.npy` embedding files.
- `.meta.json` metadata files.
- Reuse of previously generated embeddings.

This reduces repeated embedding computation.

## 13.2 SQLite Persistence

SQLite provides persistent experiment storage.

Features:

- WAL mode.
- Transactional persistence.
- Experiment status tracking.
- Query-level ranking storage.
- Reproducibility manifests.
- Historical experiment records.

---

# 14. Benchmark Results

RAGBench was evaluated using the SciFact benchmark.

### Benchmark Dataset

| Parameter | Value |
|---|---:|
| Dataset | SciFact |
| Test Documents | 5,183 |
| Queries | 300 |
| Relevance Judgments | 339 |
| Top-K | 10 |
| Random Seed | 42 |
| Hardware | Intel Core i7-1360P |
| Execution | CPU |

### Experimental Results

| ID | Configuration | Recall@10 | Precision@10 | MRR | nDCG@10 | Mean Latency (ms) | P95 Latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| E01 | Fixed + BM25 | 0.7640 | 0.0840 | 0.6195 | 0.6495 | 52.32 | 97.67 |
| E02 | Sentence + BM25 | 0.7707 | 0.0847 | 0.6121 | 0.6465 | 44.53 | 81.96 |
| E03 | Section + BM25 | 0.7740 | 0.0850 | 0.6176 | 0.6503 | 43.66 | 80.09 |
| E04 | Fixed + Dense | 0.7943 | 0.0890 | 0.6065 | 0.6500 | 29.46 | 41.32 |
| E05 | Sentence + Dense | 0.8023 | 0.0907 | 0.6049 | 0.6493 | 27.83 | 39.50 |
| E06 | Section + Dense | 0.7977 | 0.0893 | 0.6129 | 0.6545 | 44.30 | 51.64 |
| E07 | Fixed + Hybrid RRF | 0.8184 | 0.0907 | 0.6574 | 0.6923 | 122.28 | 178.17 |
| E08 | Sentence + Hybrid RRF | 0.8206 | 0.0917 | 0.6522 | 0.6903 | 124.16 | 194.43 |
| E09 | Section + Hybrid RRF | 0.8251 | 0.0913 | 0.6506 | 0.6898 | 109.53 | 174.12 |
| E10 | Fixed + Hybrid + Reranker | 0.8247 | 0.0923 | 0.6524 | 0.6875 | 825.95 | 963.57 |
| E11 | Sentence + Hybrid + Reranker | 0.8297 | 0.0930 | 0.6541 | 0.6904 | 875.81 | 972.30 |
| E12 | Section + Hybrid + Reranker | 0.8314 | 0.0930 | 0.6546 | 0.6908 | 693.27 | 1254.60 |

For detailed methodology and analysis, see:

`reports/SCIFACT_BENCHMARK_STUDY.md`

---

# 15. Research Findings

The benchmark results indicate several important observations.

### 15.1 Hybrid Retrieval

Hybrid RRF retrieval provides a strong quality-latency trade-off.

Experiment E07 achieved the highest MRR and nDCG@10 among the listed experiments.

### 15.2 Dense Retrieval

Sentence-based dense retrieval (E05) achieved the lowest mean latency among the listed experiments.

### 15.3 Section-Aware Chunking

Section-aware hybrid retrieval with reranking (E12) achieved the highest Recall@10.

### 15.4 Cross-Encoder Reranking

Reranking improved recall in the tested configurations, but introduced substantially higher latency.

### 15.5 Embedding Cache

Cold embedding generation took approximately 251.57–431.71 seconds in the reported experiments.

Cached runs reduced build time to approximately 4.51–16.25 seconds.

---

# 16. Reproducibility

RAGBench is designed to make experiment results reproducible.

The experiment manifest records information such as:

- Dataset fingerprint.
- Dataset split.
- Pipeline configuration.
- Model revisions.
- Random seed.
- Software versions.
- Hardware information.

Repeated experiments for E01, E04, and E07 produced identical retrieved document IDs, rankings, and quality metrics in the reported verification.

Latency can vary between executions because of runtime and system conditions.

---

# 17. Regression Analysis

Introduced in **v1.2.0**, Regression Analysis helps identify changes in retrieval performance across historical experiments.

The feature supports:

- Historical experiment comparison.
- Retrieval metric regression detection.
- Performance change inspection.
- Experiment history analysis.

It helps users identify whether a new pipeline configuration improves or degrades retrieval performance relative to a previous baseline.

---

# 18. Testing

RAGBench includes unit and integration tests.

Run the test suite:

```bash
pytest -q
```

The tests cover core project components, including:

- Chunking.
- Retrieval.
- Evaluation metrics.
- Storage.
- Export.
- Regression analysis.
- Experiment workflows.

---

# 19. Project Structure

```text
RAGBench/
│
├── app/
│   ├── dashboard.py
│   ├── state.py
│   ├── ui.py
│   └── pages/
│       ├── 1_Dataset_Manager.py
│       ├── 2_Pipeline_Configuration.py
│       ├── 3_Run_Experiments.py
│       ├── 4_Compare_Experiments.py
│       ├── 5_Question_Analysis.py
│       ├── 6_Reports_Export.py
│       └── 7_Regression_Analysis.py
│
├── configs/
│   └── sample_bm25.json
│
├── data/
│   └── sample/
│
├── src/
│   └── ragbench/
│       ├── caching/
│       ├── chunking/
│       ├── domain/
│       ├── embeddings/
│       ├── evaluation/
│       ├── experiments/
│       ├── ingestion/
│       ├── reporting/
│       ├── retrieval/
│       └── storage/
│
├── scripts/
│   ├── run_day1_baseline.py
│   └── run_benchmark_study.py
│
├── reports/
│   └── SCIFACT_BENCHMARK_STUDY.md
│
├── tests/
│
├── pyproject.toml
├── requirements.txt
├── README.md
├── CHANGELOG.md
└── PROJECT_STATUS.md
```

---

# 20. Optional Command-Line Workflows

RAGBench also provides command-line entry points where configured.

Run the sample configuration:

```bash
ragbench-run --config configs/sample_bm25.json
```

Run the baseline script:

```bash
python scripts/run_day1_baseline.py
```

Run the benchmark study:

```bash
python scripts/run_benchmark_study.py
```

The Streamlit dashboard remains the primary graphical interface.

---

# 21. Limitations and Future Improvements

Current limitations include:

- The primary reported benchmark study uses SciFact.
- Benchmark execution is CPU-oriented.
- The Indian Contract Act dataset acquisition was deferred because of India Code SPA/API access limitations.
- Some Windows environments may encounter PyArrow DLL loading issues; a standard-library BEIR ZIP fallback is available in the described implementation.
- Custom uploads in the cloud deployment are session-dependent.
- SQLite data in the cloud deployment may reset after sleeping or redeployment.

Potential future improvements include:

- Additional benchmark datasets.
- More embedding models.
- GPU acceleration.
- Additional retrieval algorithms.
- Expanded benchmark reporting.
- More deployment and persistence options.

---

# 22. Deployment

The project includes a Streamlit-based dashboard and a deployed demo.

**Live Demo:** https://ragbench-32y79rfxqbmqf6vedmyrd5.streamlit.app/

To run the application locally:

```bash
streamlit run app/dashboard.py
```

---

# 23. Uninstallation

To remove the local virtual environment, deactivate it first:

```bash
deactivate
```

Then delete the `.venv` directory.

On Windows PowerShell:

```powershell
Remove-Item -Recurse -Force .venv
```

This removes the project's virtual environment without deleting your source code.

---

# 24. References

1. Thakur, N., et al. (2021). *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models.*
2. Wadden, D., et al. (2020). *Fact or Fiction: Verifying Scientific Claims.*
3. Cormack, G. V., Clarke, C. L. A., and Buettcher, S. (2009). *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.*
4. SciFact dataset: [BEIR Benchmark](https://github.com/beir-cellar/beir)
5. Sentence Transformers: [Documentation](https://www.sbert.net/)
6. Hugging Face Transformers: [Documentation](https://huggingface.co/docs/transformers)
7. Streamlit: [Documentation](https://docs.streamlit.io/)

---

# Author and Project

**RAGBench — Reproducible RAG Retrieval Evaluation Workbench**

**Repository:** https://github.com/Anish-IT-eng/RAGBench

**Live Application:** https://ragbench-32y79rfxqbmqf6vedmyrd5.streamlit.app/

**Version:** v1.2.0

**Developed as a retrieval benchmarking and evaluation workbench for Retrieval-Augmented Generation systems.**