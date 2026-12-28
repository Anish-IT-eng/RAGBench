# RAGBench Project Status

## Current Milestone
Day 1 — Architecture and Working Baseline (Completed)

## Completed Features
- Phase 0 environment and dataset schema audit
- Project foundation (`pyproject.toml`, `.gitignore`, `src/ragbench/`, editable install `ragbench==0.1.0`)
- Domain dataclasses (`Document`, `Chunk`, `Query`, `RelevanceJudgment`, `DatasetBundle`, `PipelineConfig`, `ExperimentRun`, `QueryResult`) and `validate_dataset`
- SciFact loader (`huggingface_hub` + `pandas`) with SHA-256 fingerprint and strict test-split query filtering (5,183 docs, 300 queries, 339 qrels)
- Fixed-size chunker (`words`/`chars`, overlap, stable IDs) and reusable `BM25Retriever` (`rank_bm25`)
- Evaluation metrics (`recall_at_k`, `reciprocal_rank`, `mean_recall_at_k`, `mean_reciprocal_rank`)
- SQLite persistence (`datasets`, `experiments`, `query_results`, `run_summaries`)
- End-to-end SciFact BM25 baseline (`run_da1ec328eee7`: Recall@10 = 0.7640, MRR = 0.6195)

## Remaining Tasks
- Day 2: Sentence & section-aware chunkers, `transformers` + `torch` embeddings, NumPy/optional-FAISS dense retrieval, Hybrid RRF, optional CrossEncoder reranker, Precision@K & nDCG@K, embedding/index caching
- Day 3: Streamlit 7-page dashboard
- Day 4: 12-configuration SciFact study, Indian legal validation, reproducibility & performance checks
- Day 5: Documentation, clean install test, release ZIP, demo video

## Important Architecture Decisions
- Modular monolith under `src/ragbench/`
- Dataset loading via `huggingface_hub` + `pandas` (avoids `pyarrow.dataset` DLL block under Windows Application Control)
- CPU-first, memory-conscious design; FAISS optional with NumPy exact dense fallback
- Document-level evaluation maps chunk rankings back to unique `document_id`s (first/highest-scoring chunk)

## Current Test Status
`pytest -v`: 20 passed in 6.24s (unit + integration tests, no network or model downloads required).

## Known Defects / Environment Notes
- Windows Application Control blocks `.pyd` files in `pyarrow.dataset`, `faiss`, and `pymupdf` in the Anaconda3 environment
- `indiacode.nic.in` PDF URL redirects to `indiacode.gov.in` SPA HTML

## Next Exact Action
Begin Day 2: implement sentence-based and section-aware chunkers, Precision@K and nDCG@K metrics, and verify `transformers` + `torch` local embedding inference for `all-MiniLM-L6-v2`.
