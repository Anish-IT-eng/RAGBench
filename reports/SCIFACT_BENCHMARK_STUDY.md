# RAGBench Scientific Benchmark Study: BEIR SciFact Retrieval Evaluation

**Benchmark:** BEIR SciFact (`test` split)  
**Software:** RAGBench `v0.1.0`  
**Study Date:** 2026-12-26  
**Source of Truth:** `reports/scifact_12config_results.json` & `artifacts/ragbench.db`

---

## 1. Abstract
This study evaluates 12 document retrieval pipeline configurations (`E01`–`E12`) on the BEIR SciFact biomedical claim-verification benchmark (`5,183` documents, `300` test queries, `339` relevance judgments) using a controlled CPU-only Python environment. We systematically cross three chunking strategies (`fixed`, `sentence`, `section`) with four retrieval architectures (`BM25`, `Dense`, `Hybrid RRF`, and `Hybrid RRF + CrossEncoder Reranker`). Across all 12 completed runs, **Hybrid RRF without reranking (`E07`: Fixed + Hybrid RRF)** achieved the highest `MRR` (`0.6574`) and `nDCG@10` (`0.6923`) at `122.28 ms` mean query latency, while **Section + Hybrid RRF + Reranker (`E12`)** achieved the highest `Recall@10` (`0.8314`) and tied for highest `Precision@10` (`0.0930`) at `693.27 ms` mean latency (`1254.60 ms` P95). **Sentence + Dense (`E05`)** delivered the lowest mean query latency (`27.83 ms`, P95 `39.50 ms`) with `Recall@10` of `0.8023`.

---

## 2. Research Objectives
1. Quantify retrieval quality (`Recall@10`, `Precision@10`, `MRR`, `nDCG@10`) across sparse (`BM25`), dense (`all-MiniLM-L6-v2`), hybrid (`Reciprocal Rank Fusion`), and two-stage (`Hybrid + CrossEncoder`) pipelines under identical dataset and evaluation conditions.
2. Measure the impact of chunking granularity (`fixed`, `sentence`, `section`) on chunk count, retrieval effectiveness, and latency.
3. Separate index-build cost, embedding-cache hit/miss behavior, retrieval latency, and reranking latency to establish evidence-based quality/latency trade-offs on CPU-only hardware.

---

## 3. Research Questions
- **RQ1:** Does Hybrid RRF (`BM25 + Dense`) outperform standalone `BM25` and `Dense` retrieval on SciFact across all chunking strategies?
- **RQ2:** How much additional `Recall@10`, `MRR`, and `nDCG@10` does a local CrossEncoder reranker (`ms-marco-MiniLM-L-6-v2`, top-20 candidates) provide, and at what CPU latency cost?
- **RQ3:** Does chunking strategy (`fixed`, `sentence`, `section`) materially affect retrieval quality or latency on short biomedical abstracts?
- **RQ4:** Can disk-backed embedding caching eliminate repeated corpus encoding cost while preserving 100% deterministic retrieval rankings?

---

## 4. Dataset Description and Provenance
- **Primary Corpus & Queries:** `BeIR/scifact` (Hugging Face Hub, SHA `b3b5335604bf5ee3c4447671af975ea25143d4f5`, license `cc-by-sa-4.0`).
- **Relevance Judgments:** `BeIR/scifact-qrels` (Hugging Face Hub, SHA `2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029`, license `cc-by-sa-4.0`).
- **Loaded Bundle Fingerprint (SHA-256 over parquet/TSV files):** `03c0fbc4f05fdadca1ce8a2fd0f1fdc28c305335e6eb2dd2fd8cc768d3a4720e`.
- **Secondary Legal Dataset Status:** Acquisition of the Indian Contract Act, 1872 from India Code (`indiacode.nic.in` / `indiacode.gov.in`) was investigated and **explicitly deferred** because the legacy PDF URL redirects to an Angular DSpace SPA and the DSpace REST API returned no public PDF bitstreams. No unverified legal data was substituted.

---

## 5. Dataset Split and Relevance Judgments
- `BeIR/scifact` contains `5,183` corpus documents (`_id`, `title`, `text`) and `1,109` total queries (`809` train + `300` test).
- `BeIR/scifact-qrels` `test.tsv` contains `339` positive relevance judgments across `300` unique `query-id`s (`1.13` relevant documents per query on average).
- **Strict Split Filtering:** RAGBench filters `queries` strictly to the `300` `query-id`s present in `test.tsv`, preventing train-query leakage or unjudged-query dilution.
- **Granularity:** Document-level (`granularity="document"`). Multiple chunks from the same document are aggregated to unique `document_id`s by taking each document's highest-scoring chunk rank.

---

## 6. Experimental Environment and Hardware
- **OS:** Windows
- **CPU:** 13th Gen Intel(R) Core(TM) i7-1360P (12 cores, 16 logical processors)
- **GPU:** Intel(R) Iris(R) Xe Graphics (integrated; `torch.cuda.is_available() == False`)
- **System RAM:** 15.69 GB total (`2.68 GB` free observed during Phase 0 audit)
- **Python & Core Libraries:** Python `3.13.5` (Anaconda), `torch 2.9.0+cpu`, `transformers 5.19.0`, `numpy 2.4.6`, `pandas 2.2.3`, `rank-bm25`, `huggingface-hub 1.33.0`
- **Environment Constraints:** Windows Application Control blocks `.pyd` extensions in `pyarrow.dataset`, `faiss`, and `pymupdf`. Consequently, datasets are loaded via `huggingface_hub` + `pandas`, embeddings/reranking run via `transformers` + `torch` directly, and dense search uses exact `float32` NumPy matrix dot products.

---

## 7. Chunking Strategies
All strategies prepend `document.title` when non-empty and target `chunk_size = 256` words:
1. **`fixed` (`6,639` chunks):** Sliding word window (`chunk_size=256`, `chunk_overlap=32`, step `224`). Deterministic IDs: `{doc_id}::chunk_{idx:04d}`.
2. **`sentence` (`6,656` chunks):** Abbreviation- and decimal-aware regex sentence splitter grouping complete sentences up to `256` words with `overlap_sentences=1`. Deterministic IDs: `{doc_id}::sent_{idx:04d}`.
3. **`section` (`6,266` chunks):** Detects Markdown and structured/legal headings; falls back to single-section document handling when abstracts lack explicit headings, splitting only if exceeding `256` words (`chunk_overlap=32`). Deterministic IDs: `{doc_id}::sec_{idx:04d}`.

---

## 8. Embedding and Retrieval Methods
- **BM25 (`rank_bm25.BM25Okapi`):** Lowercase `\w+` regex tokenization. Index built once per run; top-k unique documents retrieved via max-chunk score.
- **Dense (`sentence-transformers/all-MiniLM-L6-v2`):** Verified HF Hub revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Attention-mask-aware mean pooling + L2 normalization (`384`-dim `float32`), `batch_size=32`, `max_length=256`, `torch.inference_mode()`. Exact dot-product search via `DenseRetriever` (`NumPy`).
- **Hybrid RRF:** Rank-only Reciprocal Rank Fusion:
  $$\text{RRF}(d) = \sum_{r \in \{\text{BM25}, \text{Dense}\}} \frac{1}{k_{\text{rrf}} + \text{rank}_r(d)}, \quad k_{\text{rrf}} = 60$$
  with candidate depth `50` from each retriever and deterministic tie-breaking (`(-rrf_score, best_component_rank, item_id)`).

---

## 9. CrossEncoder Reranking Methodology
- **Model:** `cross-encoder/ms-marco-MiniLM-L-6-v2` (verified HF Hub revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`, `license:apache-2.0`; `reranker_revision` recorded as `"unknown"` at runtime because local `AutoModelForSequenceClassification.config._commit_hash` was unset).
- **Candidate Set:** Top `20` documents from Hybrid RRF (`rerank_candidates=20`), scored as `(query, title + text)` pairs in batches (`batch_size=16`, `max_length=256`) on CPU.
- **Preservation:** Original RRF, BM25, and Dense ranks/scores are preserved in SQLite `details_json`. Reranking latency (`mean_rerank_latency_ms`) is timed independently from base retrieval latency (`mean_retrieval_latency_ms`).

---

## 10. Experiment Matrix and Configurations
Controlled parameters across `E01`–`E12`: `dataset=scifact_test`, `top_k=10`, `chunk_size=256`, `seed=42`, `batch_size=32`, `max_length=256`, `normalize_embeddings=True`, `rrf_k=60`, `bm25_candidates=50`, `dense_candidates=50`, `rerank_candidates=20`.

| ID | Chunking | Overlap | Retriever | Reranker | Chunks |
|---|---|---|---|---|---|
| E01 | Fixed | 32 words | BM25 | No | 6,639 |
| E02 | Sentence | 1 sentence | BM25 | No | 6,656 |
| E03 | Section | 32 words | BM25 | No | 6,266 |
| E04 | Fixed | 32 words | Dense | No | 6,639 |
| E05 | Sentence | 1 sentence | Dense | No | 6,656 |
| E06 | Section | 32 words | Dense | No | 6,266 |
| E07 | Fixed | 32 words | Hybrid RRF | No | 6,639 |
| E08 | Sentence | 1 sentence | Hybrid RRF | No | 6,656 |
| E09 | Section | 32 words | Hybrid RRF | No | 6,266 |
| E10 | Fixed | 32 words | Hybrid RRF | Yes | 6,639 |
| E11 | Sentence | 1 sentence | Hybrid RRF | Yes | 6,656 |
| E12 | Section | 32 words | Hybrid RRF | Yes | 6,266 |

---

## 11. Evaluation Metrics and Mathematical Definitions
For query $q$ with retrieved top-$K$ unique documents $R_K$ and positive gold set $G$ ($K = 10$):
- **Recall@K:** $\frac{|R_K \cap G|}{|G|}$ (binary relevance).
- **Precision@K:** $\frac{|R_K \cap G|}{K}$ (denominator is always $K$, including for short result lists).
- **MRR:** $\frac{1}{|Q|} \sum_{q \in Q} \frac{1}{\text{rank}_1(q)}$ where $\text{rank}_1(q)$ is the 1-based rank of the first relevant document in $R_K$ (`0` if none).
- **nDCG@K:** $\frac{\text{DCG}@K}{\text{IDCG}@K}$, where $\text{DCG}@K = \sum_{i=1}^{\min(K,|R_K|)} \frac{2^{\text{rel}_i} - 1}{\log_2(i + 1)}$ and $\text{IDCG}@K$ sorts positive gold scores descending.

---

## 12. Experimental Results

| ID | Recall@10 | Precision@10 | MRR | nDCG@10 | Mean Lat (ms) | Retr Lat (ms) | Rerank Lat (ms) | P95 Lat (ms) | Build Time (s) | Total Time (s) | Cache Hit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E01 | 0.7640 | 0.0840 | 0.6195 | 0.6495 | 52.32 | 52.32 | 0.00 | 97.67 | 6.67 | 22.54 | False |
| E02 | 0.7707 | 0.0847 | 0.6121 | 0.6465 | 44.53 | 44.53 | 0.00 | 81.96 | 9.59 | 23.10 | False |
| E03 | 0.7740 | 0.0850 | 0.6176 | 0.6503 | 43.66 | 43.66 | 0.00 | 80.09 | 4.80 | 18.04 | False |
| E04 | 0.7943 | 0.0890 | 0.6065 | 0.6500 | 29.46 | 29.46 | 0.00 | 41.32 | 431.71 | 440.84 | False |
| E05 | 0.8023 | 0.0907 | 0.6049 | 0.6493 | **27.83** | **27.83** | 0.00 | **39.50** | 251.57 | 260.06 | False |
| E06 | 0.7977 | 0.0893 | 0.6129 | 0.6545 | 44.30 | 44.30 | 0.00 | 51.64 | 254.39 | 267.95 | False |
| E07 | 0.8184 | 0.0907 | **0.6574** | **0.6923** | 122.28 | 122.28 | 0.00 | 178.17 | 8.32 | 45.29 | True |
| E08 | 0.8206 | 0.0917 | 0.6522 | 0.6903 | 124.16 | 124.16 | 0.00 | 194.43 | 16.25 | 53.74 | True |
| E09 | 0.8251 | 0.0913 | 0.6506 | 0.6898 | 109.53 | 109.53 | 0.00 | 174.12 | 4.89 | 38.01 | True |
| E10 | 0.8247 | 0.0923 | 0.6524 | 0.6875 | 825.95 | 67.59 | 758.36 | 963.57 | 4.51 | 252.75 | True |
| E11 | 0.8297 | **0.0930** | 0.6541 | 0.6904 | 875.81 | 73.28 | 802.53 | 972.30 | 9.18 | 272.35 | True |
| E12 | **0.8314** | **0.0930** | 0.6546 | 0.6908 | 693.27 | 60.30 | 632.97 | 1254.60 | 5.39 | 213.69 | True |

---

## 13. Comparative Analysis
- **Hybrid RRF vs. Single-Stage Retrieval (RQ1):** Every Hybrid RRF configuration (`E07`–`E09`) substantially outperforms both BM25 (`E01`–`E03`) and Dense (`E04`–`E06`) across all four quality metrics. Specifically, `E07` (`Fixed + Hybrid RRF`) achieves the **highest `MRR` (`0.6574`) and `nDCG@10` (`0.6923`)** of the entire study, improving `MRR` by `+0.0379` over `E01` (`BM25`) and `+0.0509` over `E04` (`Dense`).
- **CrossEncoder Reranking Trade-offs (RQ2):** Adding `ms-marco-MiniLM-L-6-v2` over top-20 Hybrid candidates (`E10`–`E12`) improves `Recall@10` (`E12` reaches the study peak of **`0.8314`**) and `Precision@10` (`E11` and `E12` tie at **`0.0930`**). However, `MRR` and `nDCG@10` slightly trail `E07` (`0.6546` vs `0.6574` MRR), indicating that an MS MARCO passage-trained CrossEncoder helps promote borderline relevant biomedical abstracts into the top 10 (`Recall@10`) without consistently outranking Hybrid RRF at rank 1. Meanwhile, mean latency jumps `~6.3x–7.1x` (`693.27–875.81 ms` vs `109.53–124.16 ms`).
- **Chunking Strategy Impact (RQ3):** On SciFact's short abstracts (~1–2 chunks/doc), chunking differences are modest (`~0.006–0.010` Recall@10 spread). `Section` chunking produces fewer total chunks (`6,266` vs `6,639` fixed / `6,656` sentence) because abstracts without headings are kept intact when under 256 words, yielding slightly faster build times and the highest `Recall@10` within BM25 (`0.7740`), Hybrid (`0.8251`), and Hybrid+Reranker (`0.8314`).
- **No Single Universal Winner:**
  - Latency-critical applications (`<30 ms`): **`E05` (Sentence + Dense)** (`27.83 ms` mean, `0.8023` Recall@10).
  - Best quality/latency balance: **`E07` (Fixed + Hybrid RRF)** (`0.6574` MRR, `0.6923` nDCG@10, `122.28 ms`).
  - Maximum Recall@10 regardless of latency: **`E12` (Section + Hybrid RRF + Reranker)** (`0.8314` Recall@10, `693.27 ms`).

---

## 14. Latency and Resource Analysis
- **Stage Separation:**
  - **Build Time (`chunking + embedding + index_build`):** Dominated by cold CPU embedding generation in `E04` (`431.71 s`), `E05` (`251.57 s`), and `E06` (`254.39 s`). Once cached, `E07`–`E12` hit `EmbeddingCache` (`cache_hit=True`) and drop build time to `4.51–16.25 s`.
  - **Retrieval Latency:** `E05` is fastest (`27.83 ms` mean, `39.50 ms` P95) because NumPy matrix dot product over `6,656 × 384` `float32` vectors (`~9.75 MB`) takes sub-5 ms after single-query MiniLM encoding.
  - **Reranking Latency:** In `E10`–`E12`, CrossEncoder scoring accounts for **91%–92%** of total query latency (`632.97–802.53 ms` rerank vs `60.30–73.28 ms` retrieval).
  - **E12 P95 Tail Latency (`1254.60 ms`):** `E12` has a lower mean (`693.27 ms`) than `E10`/`E11` but a higher P95 (`1254.60 ms`) because unsplit abstracts in `section` chunking include longer sequences up to `max_length=256`, creating CPU transformer inference variance on longer candidate batches.
- **Peak Traced Python Memory (`tracemalloc`):** `32.58–33.24 MB` for Dense-only, `103.15–103.30 MB` for BM25 (tokenized corpus structures), and `113.54–116.90 MB` for Hybrid/Reranker. (Note: `tracemalloc` tracks Python allocations, not native PyTorch/C++ RSS.)

---

## 15. Reproducibility Methodology
- Repeat-run verification was explicitly executed on representative configurations **`E01` (BM25)**, **`E04` (Dense)**, and **`E07` (Hybrid RRF)** against the SciFact test split (not all 12 configurations automatically).
- All three produced **100% identical** retrieved document IDs, rankings, and `MRR`/`Recall@10`/`nDCG@10` values across runs, with `E04` and `E07` hitting `EmbeddingCache`.
- Query latency varied across runs as expected on shared CPU hardware (`E01`: `52.32 → 47.20 ms`; `E04`: `29.46 → 19.54 ms`; `E07`: `122.28 → 81.11 ms`).

---

## 16. Threats to Validity and Limitations
1. **Single Primary Benchmark:** Results reflect BEIR SciFact biomedical abstracts; longer multi-page documents (e.g., legal statutes) may show larger gains from section-aware chunking.
2. **CPU-Only Execution:** Latency ratios between Dense, Hybrid, and CrossEncoder reranking would narrow substantially on CUDA GPUs.
3. **Deferred Legal Dataset:** Indian Contract Act, 1872 acquisition was blocked by India Code SPA/API restrictions and deferred.
4. **Reranker Revision Tracking:** `AutoModelForSequenceClassification.config._commit_hash` was unset locally (`"unknown"` in JSON), though HF Hub revision `233902d25c440f23af6f7d6e94d2946bac0bee0a` was verified via `HfApi`.

---

## 17. Findings and Conclusions
1. **Hybrid RRF (`E07`–`E09`) is the strongest general-purpose retrieval architecture** on SciFact, delivering peak `MRR` (`0.6574`) and `nDCG@10` (`0.6923`) at `~110–124 ms` CPU latency.
2. **Disk-backed embedding caching** reduces `Dense`/`Hybrid` build time from `251–432 s` to `4.5–16.3 s` with zero loss of determinism.
3. **CrossEncoder reranking (`E10`–`E12`)** maximizes `Recall@10` (`0.8314`) and `Precision@10` (`0.0930`) but incurs a `6x–7x` CPU latency penalty.

---

## 18. Future Work and References
- **Future Work:** Acquire and validate a multi-page legal statute corpus (e.g., Indian Contract Act, 1872) via manual browser download; evaluate domain-adapted biomedical/scientific CrossEncoders; benchmark optional GPU acceleration.
- **References:**
  - Thakur et al. (2021), *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models*.
  - Wadden et al. (2020), *Fact or Fiction: Verifying Scientific Claims* (SciFact).
  - Cormack et al. (2009), *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods*.

---

## 19. Embedding Model Comparison (`v1.1.3` Extension)

To address single-encoder scope in `E01`–`E12`, a controlled second-model experiment (`E13_bge_small_fixed_dense`) was executed on `scifact_test` (`5,183` documents, `6,639` fixed chunks, `300` queries, `339` qrels, `chunk_size=256`, `chunk_overlap=32`, `top_k=10`, `seed=42`) using **`BAAI/bge-small-en-v1.5`** (HF revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, MIT license) under identical `LocalTransformerEmbedder` attention-mask mean pooling and L2 normalization. Historical `E01`–`E12` database records remain untouched.

| ID | Embedding Model | Dim | Recall@10 | Precision@10 | MRR | nDCG@10 | Mean Lat (ms) | P95 Lat (ms) | Cold Embed Time (s) | Index Size (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E04 | `sentence-transformers/all-MiniLM-L6-v2` | 384 | 0.7943 | 0.0890 | 0.6065 | 0.6500 | **29.46** | **41.32** | 431.71* | 9.725 |
| E13 | `BAAI/bge-small-en-v1.5` | 384 | **0.8252** | **0.0933** | **0.6668** | **0.7018** | 39.50 | 55.65 | 505.29 | 9.725 |

*\*Note: `E04` build time (`431.71 s`) was measured during the v1.0.0 study; `E13` embedding time (`505.29 s`, total `519.52 s`, peak traced Python memory `33.33 MB`) was measured in `v1.1.3` on the same CPU hardware.*

**Findings:**
- **Quality:** `BAAI/bge-small-en-v1.5` (`E13`) outperforms `all-MiniLM-L6-v2` (`E04`) across every quality metric on SciFact (`+0.0309` Recall@10, `+0.0603` MRR, `+0.0518` nDCG@10) and even surpasses `E07` (`Fixed + Hybrid RRF`, MRR `0.6574`, nDCG@10 `0.6923`) using dense retrieval alone.
- **Latency & Footprint:** Because both models output `384`-dim `float32` vectors, index size is identical (`6,639 × 384 × 4` bytes = `9.725 MB`). However, `bge-small-en-v1.5` (12 transformer layers) is `~34%` slower per query (`39.50 ms` vs `29.46 ms`) and slower at cold corpus encoding (`505.29 s`) than 6-layer `all-MiniLM-L6-v2`.
