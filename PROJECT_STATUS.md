# RAGBench Project Status

## Current Milestone
Day 2 — Retrieval Foundations (Completed)

## Completed Features
- **Day 1:** Project foundation, domain models & validation, SciFact loader, fixed chunker, `BM25Retriever`, `Recall@K` & `MRR`, SQLite persistence, and SciFact BM25 baseline.
- **Day 2:** Sentence-based chunker, section-aware chunker, `Precision@K` & graded `nDCG@K`, `LocalTransformerEmbedder` (`all-MiniLM-L6-v2` via `transformers` + `torch`), NumPy `DenseRetriever`, `HybridRRFRetriever`, and `EmbeddingCache`.

## Remaining Tasks
- Day 3: Unified experiment runner & Streamlit 7-page dashboard.
- Day 4: Optional CrossEncoder reranker, 12-configuration SciFact study, reproducibility checks.
- Day 5: Documentation, clean install test, release ZIP.
