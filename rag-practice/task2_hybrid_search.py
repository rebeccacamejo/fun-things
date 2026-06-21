"""
Task 2: BM25 + vector hybrid search with Reciprocal Rank Fusion (RRF).

INTERVIEW DECISIONS:

WHY HYBRID SEARCH?
- Dense (vector) search excels at semantic similarity: "automobile" finds docs about "cars."
- Sparse (BM25) search excels at exact keyword matching and rare terms: model names,
  error codes, proper nouns. Neither dominates; they're complementary.
- Paper "BEIR Benchmark" (Thakur et al., 2021) showed BM25 outperforms dense retrieval
  on many out-of-domain datasets. Hybrid consistently outperforms both.

WHY RRF OVER SCORE FUSION?
- Score fusion requires normalizing scores from two different distributions (BM25 scores
  are unbounded; cosine similarity is [-1, 1]). Normalization choices introduce bias.
- RRF only uses rank position, not score magnitude. It's distribution-agnostic and
  remarkably robust. Formula: RRF(d) = Σ 1/(k + rank_i(d)), k=60 is the standard default
  (from Cormack et al., 2009 — the paper showed k=60 minimizes sensitivity to outliers).

BM25 IMPLEMENTATION:
- rank-bm25 library uses Okapi BM25 with k1=1.5, b=0.75 defaults.
  These are the original Robertson et al. values, validated across many collections.
"""

from rank_bm25 import BM25Okapi
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.schema import Document
from docs.generate_docs import get_documents
import numpy as np
from typing import List, Tuple


def tokenize_for_bm25(text: str) -> List[str]:
    """
    Simple whitespace + lowercase tokenizer.

    INTERVIEW NOTE: In production you'd use a proper tokenizer (e.g., spaCy or NLTK)
    with stopword removal and stemming. For this demo, simplicity is fine — BM25 is
    relatively robust to tokenization choices compared to dense retrieval.
    """
    return text.lower().split()


def build_hybrid_index(chunk_size: int = 200, chunk_overlap: int = 40):
    """Returns BM25 index, FAISS vectorstore, and the list of chunks (needed for BM25 retrieval)."""
    raw_docs = get_documents()
    lc_docs = [
        Document(page_content=text, metadata={"doc_id": i, "source": f"doc_{i}"})
        for i, text in enumerate(raw_docs)
    ]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(lc_docs)
    print(f"[Hybrid] {len(lc_docs)} docs → {len(chunks)} chunks")

    # BM25: tokenize each chunk and build the corpus
    tokenized_corpus = [tokenize_for_bm25(chunk.page_content) for chunk in chunks]
    bm25 = BM25Okapi(tokenized_corpus)

    # Dense: same embedding model as Task 1 (required for fair comparison in Task 4)
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    vectorstore = FAISS.from_documents(chunks, embeddings)
    print(f"[Hybrid] BM25 corpus: {len(tokenized_corpus)} docs | FAISS: {vectorstore.index.ntotal} vectors")

    return bm25, vectorstore, chunks, embeddings


def reciprocal_rank_fusion(
    bm25_ranked: List[int],
    dense_ranked: List[int],
    k: int = 60,
) -> List[Tuple[int, float]]:
    """
    Merge two ranked lists of chunk indices using RRF.

    INTERVIEW WALKTHROUGH:
    1. For each retriever, we have an ordered list of chunk indices (rank 0 = best).
    2. For each chunk, sum 1/(k + rank) across all retrievers that returned it.
    3. Sort by this combined score descending.

    k=60: The constant smooths the rank distribution. Without it (k=0), rank 1 gets
    score 1.0 and rank 2 gets 0.5 — a huge jump. k=60 makes the curve smoother:
    rank 1 → 1/61 ≈ 0.0164, rank 2 → 1/62 ≈ 0.0161. This means a result that's
    rank 1 in one list and rank 100 in another beats a result that's rank 2 in both —
    which is usually the right behavior.
    """
    scores: dict[int, float] = {}

    for rank, chunk_idx in enumerate(bm25_ranked):
        scores[chunk_idx] = scores.get(chunk_idx, 0.0) + 1.0 / (k + rank)

    for rank, chunk_idx in enumerate(dense_ranked):
        scores[chunk_idx] = scores.get(chunk_idx, 0.0) + 1.0 / (k + rank)

    # Sort by RRF score descending
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def hybrid_retrieve(
    bm25,
    vectorstore,
    chunks: List[Document],
    query: str,
    top_k: int = 10,
    final_k: int = 3,
) -> List[Tuple[Document, float]]:
    """
    INTERVIEW NOTE on top_k vs final_k:
    - We ask each retriever for top_k=10 candidates (wider net).
    - RRF fuses them and we return the top final_k=3.
    - Why not just ask each for 3? Because a doc ranked #4 by BM25 and #2 by dense
      might be the true best answer — you'd miss it if you truncated at k=3 early.
      This is the "recall before precision" principle.
    """
    # --- BM25 retrieval ---
    query_tokens = tokenize_for_bm25(query)
    bm25_scores = bm25.get_scores(query_tokens)
    # argsort ascending, flip to get descending, take top_k
    bm25_ranked = np.argsort(bm25_scores)[::-1][:top_k].tolist()

    # --- Dense retrieval ---
    dense_results = vectorstore.similarity_search_with_score(query, k=top_k)
    # FAISS returns (Document, score) — we need the chunk index
    # We identify chunks by matching page_content (works because chunks are unique)
    content_to_idx = {chunk.page_content: i for i, chunk in enumerate(chunks)}
    dense_ranked = []
    for doc, _ in dense_results:
        idx = content_to_idx.get(doc.page_content)
        if idx is not None:
            dense_ranked.append(idx)

    # --- RRF fusion ---
    fused = reciprocal_rank_fusion(bm25_ranked, dense_ranked)
    top_results = fused[:final_k]

    return [(chunks[idx], score) for idx, score in top_results]


if __name__ == "__main__":
    print("=" * 60)
    print("TASK 2: HYBRID SEARCH (BM25 + VECTOR + RRF)")
    print("=" * 60)

    bm25, vectorstore, chunks, embeddings = build_hybrid_index()

    test_queries = [
        "How do black holes form?",
        "What is CRISPR used for?",
        "Explain the transformer architecture in AI",
        "What happened at the Berlin Conference?",
        "How does the carbon cycle work?",
    ]

    for query in test_queries:
        print(f"\n{'─'*50}")
        print(f"QUERY: {query}")
        results = hybrid_retrieve(bm25, vectorstore, chunks, query)
        for i, (doc, rrf_score) in enumerate(results):
            print(f"  [{i+1}] rrf={rrf_score:.5f} | {doc.metadata['source']} | {doc.page_content[:100]}...")
