### Day 2 — RAGBench

**What I did today**
- Implemented fixed, sentence-based, and section-aware chunking strategies.
- Integrated local dense embeddings using `all-MiniLM-L6-v2`.
- Implemented NumPy-based dense retrieval and hybrid retrieval using Reciprocal Rank Fusion (RRF).
- Added embedding caching to reduce repeated model inference.
- Extended evaluation metrics with Precision@K and nDCG@K.
- Added tests for chunking, embeddings, dense retrieval, hybrid retrieval, and caching.

**What I learned, or what blocked me**
- Learned the differences between keyword-based BM25 and semantic dense retrieval.
- Understood how chunking strategies affect retrieval quality.
- Learned how Reciprocal Rank Fusion combines multiple retrieval rankings.
- Implemented attention-mask mean pooling and L2 normalization for sentence embeddings.
- Faced Windows Application Control restrictions with `sentence-transformers` and FAISS; worked around them using Transformers, PyTorch, and NumPy directly.

**Plan for the next day**
- Build the Streamlit dashboard.
- Add dataset management and pipeline configuration.
- Implement experiment execution and comparison interfaces.
- Add query-level analysis and report exports.
- Test the complete dashboard workflow.

**Hours spent on this day:** [Enter actual hours]

**Link to your work so far:** https://github.com/Anish-IT-eng/RAGBench
