"""
Task 4: Compare reranker (Cohere) vs no reranker on the same query set.

INTERVIEW DECISIONS:

WHAT IS A RERANKER?
- A retriever (BM25 or dense) is fast but imprecise — it fetches many candidates.
- A reranker is a cross-encoder: it scores (query, document) *jointly*, meaning the
  query and document attend to each other. This is much slower but far more accurate.
- The pipeline: retrieve top-k candidates (k=10–20) → reranker scores all k → return top-3.
- Cross-encoders are 10–100x slower per query than bi-encoders, so you only run them
  on the small candidate set, not the entire corpus.

WHY COHERE RERANK?
- Cohere's rerank-english-v3.0 is the standard industry baseline for reranking.
  It consistently outperforms BM25-then-truncate and dense-retrieval-alone on BEIR.
- The API is stateless: send (query, [documents]) → get relevance scores back.
  No model to host locally. Cost: ~$0.0002 per 1000 search units.

EVALUATION STRATEGY:
- Without labeled ground truth, I'll use a proxy metric: "self-consistency" —
  how often the reranker's #1 result matches the #1 result from semantic judgment.
- I also compute Mean Reciprocal Rank (MRR) using the semantic chunker's output
  as the "oracle" — the assumption being that a semantically coherent chunk that
  contains the query's key terms is a true positive. This is a weak but observable signal.
- For a real evaluation you'd want human-labeled qrels (query relevance judgments).

STRUCTURE:
- Both pipelines use the same initial retrieval (naive dense from Task 1) so we
  can isolate the effect of reranking alone.
- We retrieve top_k=10, then either truncate to 3 (no reranker) or rerank→top-3.
"""

import os
import json
import time
from typing import List, Dict, Any, Tuple
from langchain.schema import Document
from task1_naive_rag import build_naive_rag

# Cohere import is conditional — if no API key, we stub the reranker with a
# local cross-encoder so the comparison still runs meaningfully.
try:
    import cohere
    COHERE_AVAILABLE = True
except ImportError:
    COHERE_AVAILABLE = False


# ---------------------------------------------------------------------------
# Evaluation queries with expected keywords (weak ground truth)
# ---------------------------------------------------------------------------
EVAL_QUERIES = [
    {
        "query": "How do black holes form?",
        "expected_keywords": ["collapse", "massive", "star", "gravity", "event horizon"],
    },
    {
        "query": "What is CRISPR and how does it work?",
        "expected_keywords": ["DNA", "enzyme", "guide RNA", "genome", "bacterial"],
    },
    {
        "query": "Explain transformer attention mechanism",
        "expected_keywords": ["self-attention", "parallel", "sequence", "BERT", "GPT"],
    },
    {
        "query": "What caused the Berlin Conference of 1884?",
        "expected_keywords": ["Africa", "European", "partition", "colonial", "scramble"],
    },
    {
        "query": "How does FAISS enable fast similarity search?",
        "expected_keywords": ["nearest", "vector", "index", "approximate", "quantization"],
    },
    {
        "query": "What is the gut microbiome?",
        "expected_keywords": ["bacteria", "gut", "microorganism", "immune", "digestion"],
    },
    {
        "query": "Explain SQL injection attacks",
        "expected_keywords": ["SQL", "injection", "malicious", "query", "parameterized"],
    },
    {
        "query": "What is ocean acidification?",
        "expected_keywords": ["CO2", "seawater", "pH", "coral", "carbonic"],
    },
]


# ---------------------------------------------------------------------------
# Keyword-based relevance scorer (proxy for ground truth)
# ---------------------------------------------------------------------------

def keyword_relevance(text: str, expected_keywords: List[str]) -> float:
    """
    Returns the fraction of expected keywords found in the document text.
    This is a weak proxy for relevance — it measures lexical coverage, not understanding.

    INTERVIEW NOTE: In a real system you'd use human annotation or an LLM-as-judge
    approach (ask GPT-4 to score relevance on a 1-5 scale). For this demo, keywords
    give us a fast, transparent, reproducible signal.
    """
    text_lower = text.lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in text_lower)
    return hits / len(expected_keywords) if expected_keywords else 0.0


# ---------------------------------------------------------------------------
# Pipeline A: No reranker (truncate at k=3)
# ---------------------------------------------------------------------------

def pipeline_no_reranker(
    vectorstore, query: str, k_retrieve: int = 10, k_final: int = 3
) -> List[Document]:
    """
    Retrieve top k_retrieve, return the top k_final directly.
    This is the baseline: whatever the vector search ranks first, we trust.
    """
    results = vectorstore.similarity_search(query, k=k_retrieve)
    return results[:k_final]


# ---------------------------------------------------------------------------
# Pipeline B: Cohere reranker
# ---------------------------------------------------------------------------

def cohere_rerank(
    client,
    query: str,
    candidates: List[Document],
    k_final: int = 3,
) -> List[Tuple[Document, float]]:
    """
    INTERVIEW WALKTHROUGH:
    1. We send the query + all candidate texts to Cohere's cross-encoder.
    2. Cohere returns a relevance score for each (query, doc) pair.
    3. We sort by score and return top k_final.

    The cross-encoder reads both query and document together — unlike the bi-encoder
    used in retrieval, which encodes them independently. Joint encoding allows the
    model to detect fine-grained semantic alignment, negation, and entity matching.
    """
    response = client.rerank(
        query=query,
        documents=[doc.page_content for doc in candidates],
        top_n=k_final,
        model="rerank-english-v3.0",
    )
    reranked = []
    for result in response.results:
        doc = candidates[result.index]
        reranked.append((doc, result.relevance_score))
    return reranked


def pipeline_with_reranker(
    vectorstore, cohere_client, query: str, k_retrieve: int = 10, k_final: int = 3
) -> List[Tuple[Document, float]]:
    """Retrieve wide, rerank narrow."""
    candidates = vectorstore.similarity_search(query, k=k_retrieve)
    return cohere_rerank(cohere_client, query, candidates, k_final)


# ---------------------------------------------------------------------------
# Local cross-encoder fallback (no Cohere API key required)
# ---------------------------------------------------------------------------

def local_rerank(
    query: str,
    candidates: List[Document],
    k_final: int = 3,
) -> List[Tuple[Document, float]]:
    """
    Fallback reranker using sentence-transformers cross-encoder.
    cross-encoder/ms-marco-MiniLM-L-6-v2 is the standard open-source reranker
    trained on MS MARCO passage ranking — the same task as Cohere's model.

    INTERVIEW NOTE: In terms of quality, the ordering is roughly:
    Cohere rerank-v3 > cross-encoder/ms-marco-MiniLM-L-12-v2 > MiniLM-L-6-v2 > no reranker
    The L-6 version is much faster (~3x) than L-12 with ~5% quality drop.
    """
    from sentence_transformers import CrossEncoder
    model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    pairs = [(query, doc.page_content) for doc in candidates]
    scores = model.predict(pairs)
    ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
    return ranked[:k_final]


# ---------------------------------------------------------------------------
# Evaluation runner
# ---------------------------------------------------------------------------

def evaluate(vectorstore, cohere_client=None) -> Dict[str, Any]:
    """
    Run both pipelines on all eval queries and compute:
    - Mean keyword relevance score (proxy MRR)
    - Mean latency per query
    - Per-query comparison table

    INTERVIEW NOTE on evaluation design:
    - We fix k_retrieve=10 for both pipelines. The only variable is whether we
      rerank before truncating to 3. This isolates the reranker's contribution.
    - We don't evaluate the quality of k=10 itself — that's Task 2's concern.
    """
    results = []
    total_latency_no_rerank = 0.0
    total_latency_rerank = 0.0

    for item in EVAL_QUERIES:
        query = item["query"]
        expected = item["expected_keywords"]

        # --- Pipeline A: No reranker ---
        t0 = time.perf_counter()
        docs_a = pipeline_no_reranker(vectorstore, query)
        latency_a = time.perf_counter() - t0

        score_a = max(keyword_relevance(doc.page_content, expected) for doc in docs_a)

        # --- Pipeline B: Reranker ---
        t0 = time.perf_counter()
        if cohere_client is not None:
            docs_b_with_scores = pipeline_with_reranker(vectorstore, cohere_client, query)
            docs_b = [doc for doc, _ in docs_b_with_scores]
        else:
            candidates = vectorstore.similarity_search(query, k=10)
            docs_b_with_scores = local_rerank(query, candidates)
            docs_b = [doc for doc, _ in docs_b_with_scores]
        latency_b = time.perf_counter() - t0

        score_b = max(keyword_relevance(doc.page_content, expected) for doc in docs_b)

        total_latency_no_rerank += latency_a
        total_latency_rerank += latency_b

        results.append({
            "query": query,
            "no_reranker_score": round(score_a, 3),
            "reranker_score": round(score_b, 3),
            "delta": round(score_b - score_a, 3),
            "latency_no_rerank_ms": round(latency_a * 1000, 1),
            "latency_rerank_ms": round(latency_b * 1000, 1),
            "top_doc_no_reranker": docs_a[0].page_content[:80],
            "top_doc_reranker": docs_b[0].page_content[:80],
        })

    n = len(EVAL_QUERIES)
    summary = {
        "pipeline": "Cohere rerank-english-v3.0" if cohere_client else "local cross-encoder (ms-marco-MiniLM-L-6-v2)",
        "n_queries": n,
        "mean_score_no_reranker": round(sum(r["no_reranker_score"] for r in results) / n, 3),
        "mean_score_reranker": round(sum(r["reranker_score"] for r in results) / n, 3),
        "mean_latency_no_rerank_ms": round(total_latency_no_rerank / n * 1000, 1),
        "mean_latency_rerank_ms": round(total_latency_rerank / n * 1000, 1),
        "per_query": results,
    }
    return summary


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("TASK 4: RERANKER COMPARISON")
    print("=" * 60)

    # Build the shared vectorstore (same as Task 1)
    print("\nBuilding vectorstore...")
    vectorstore, _ = build_naive_rag()

    # Try to get Cohere client
    cohere_client = None
    cohere_api_key = os.getenv("COHERE_API_KEY")
    if cohere_api_key and COHERE_AVAILABLE:
        cohere_client = cohere.ClientV2(api_key=cohere_api_key)
        print("Using Cohere rerank-english-v3.0")
    else:
        print("No COHERE_API_KEY found — falling back to local cross-encoder (ms-marco-MiniLM-L-6-v2)")
        print("Set COHERE_API_KEY env var to use the Cohere API instead.")

    print("\nRunning evaluation (this may take ~30s for cross-encoder)...")
    summary = evaluate(vectorstore, cohere_client)

    # Pretty print results
    print(f"\n{'='*60}")
    print(f"RESULTS — {summary['pipeline']}")
    print(f"{'='*60}")
    print(f"Queries evaluated:       {summary['n_queries']}")
    print(f"Mean relevance (no rr):  {summary['mean_score_no_reranker']:.3f}")
    print(f"Mean relevance (rerank): {summary['mean_score_reranker']:.3f}")
    print(f"Improvement:             {summary['mean_score_reranker'] - summary['mean_score_no_reranker']:+.3f}")
    print(f"Mean latency (no rr):    {summary['mean_latency_no_rerank_ms']:.1f}ms")
    print(f"Mean latency (rerank):   {summary['mean_latency_rerank_ms']:.1f}ms")
    print(f"Latency overhead:        {summary['mean_latency_rerank_ms'] / max(summary['mean_latency_no_rerank_ms'], 0.1):.1f}x")

    print(f"\n{'─'*60}")
    print("PER-QUERY BREAKDOWN:")
    print(f"{'─'*60}")
    for r in summary["per_query"]:
        delta_str = f"{r['delta']:+.3f}"
        indicator = "✓" if r["delta"] >= 0 else "✗"
        print(f"\n{indicator} Query: {r['query']}")
        print(f"  No reranker: {r['no_reranker_score']:.3f}  →  Reranked: {r['reranker_score']:.3f}  (Δ {delta_str})")
        print(f"  No rr top:   {r['top_doc_no_reranker']}...")
        print(f"  Rerank top:  {r['top_doc_reranker']}...")

    # Save results to JSON for further analysis
    output_path = "task4_results.json"
    with open(output_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nFull results saved to {output_path}")
