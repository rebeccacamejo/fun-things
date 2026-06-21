"""
Task 7: Context assembly function that ranks by relevance + recency.

INTERVIEW DECISIONS:

WHAT IS CONTEXT ASSEMBLY?
RAG retrieval returns a set of chunks. Before stuffing them into a prompt, you need
to decide: which chunks to include, in what order, and how to format them.
Naive RAG just concatenates the top-k by vector similarity. That's suboptimal because:

1. RECENCY BIAS: A 2015 paper may be more similar to the query than a 2023 paper,
   but the user likely wants recent information. Relevance-only retrieval is time-blind.
2. REDUNDANCY: Two chunks from the same document may cover the same ground.
   Including both wastes context window tokens and dilutes other useful content.
3. ORDERING MATTERS: LLMs suffer from "lost in the middle" — they recall information
   near the beginning and end of the context better than the middle. Putting the most
   relevant chunk first is the right call.

SCORING FUNCTION:
  final_score = α × relevance_score + β × recency_score + γ × authority_score

Where:
  - relevance_score: cosine similarity to the query (from vector search), normalized [0,1]
  - recency_score: decays with document age using an exponential decay: exp(-λ × years_old)
    λ=0.3 gives a half-life of ~2.3 years. Documents from this year score 1.0,
    5-year-old docs score ~0.22.
  - authority_score: log-normalized citation_count — measures how influential the doc is.
    log(1 + citations) / log(1 + max_citations) — prevents a single highly-cited paper
    from dominating purely on citation count.
  - Weights: α=0.6, β=0.25, γ=0.15 by default.
    Relevance dominates because it's the primary retrieval signal. Recency is the main
    secondary signal. Authority is a weak tiebreaker. These weights should be tuned
    via offline eval on a labeled query set.

DEDUPLICATION:
  Maximal Marginal Relevance (MMR) selects chunks that are relevant to the query
  but dissimilar to already-selected chunks. This prevents redundant content.
  MMR_score(d) = λ × sim(d, query) - (1-λ) × max_sim(d, selected)
  Standard λ=0.7 (favor relevance over diversity).
"""

import math
import time
from typing import List, Dict, Any, Optional
import numpy as np
from sentence_transformers import SentenceTransformer
import weaviate
import weaviate.classes as wvc
from task5_weaviate_ingest import build_weaviate_index, COLLECTION_NAME


# ──────────────────────────────────────────────
# Scoring components
# ──────────────────────────────────────────────

CURRENT_YEAR = 2024  # fixed for reproducibility

def recency_score(year: int, decay_lambda: float = 0.3) -> float:
    """
    Exponential decay: score = exp(-λ × years_old).
    λ=0.3: half-life ≈ 2.3 years.
    - 2024 → 1.000
    - 2022 → exp(-0.6) ≈ 0.549
    - 2019 → exp(-1.5) ≈ 0.223
    - 2015 → exp(-2.7) ≈ 0.067

    INTERVIEW NOTE: Why exponential decay over linear?
    Linear (1 - years/max_years) would give 0 for the oldest document, which is
    too harsh. Exponential asymptotes toward 0, so very old docs still contribute
    a small positive recency signal rather than being zeroed out.
    """
    years_old = max(0, CURRENT_YEAR - year)
    return math.exp(-decay_lambda * years_old)


def authority_score(citation_count: int, max_citations: int) -> float:
    """
    Log-normalized citation score: log(1+c) / log(1+max_c).
    The +1 prevents log(0) for uncited papers and gives them score > 0.
    Log normalization compresses the long tail — a paper with 1000 citations
    shouldn't completely dominate one with 500.
    """
    if max_citations == 0:
        return 0.0
    return math.log1p(citation_count) / math.log1p(max_citations)


def composite_score(
    relevance: float,
    year: int,
    citation_count: int,
    max_citations: int,
    alpha: float = 0.6,
    beta: float = 0.25,
    gamma: float = 0.15,
) -> float:
    """
    Weighted composite: α·relevance + β·recency + γ·authority
    Weights sum to 1.0 for interpretability.
    """
    r = recency_score(year)
    a = authority_score(citation_count, max_citations)
    return alpha * relevance + beta * r + gamma * a


# ──────────────────────────────────────────────
# MMR deduplication
# ──────────────────────────────────────────────

def mmr_select(
    candidates: List[Dict],
    query_vector: np.ndarray,
    model: SentenceTransformer,
    k: int = 5,
    mmr_lambda: float = 0.7,
) -> List[Dict]:
    """
    Maximal Marginal Relevance selection.

    INTERVIEW WALKTHROUGH:
    1. Start with empty selected set.
    2. In each iteration, pick the candidate that maximizes:
       MMR = λ × sim(candidate, query) − (1−λ) × max sim(candidate, already selected)
    3. Repeat until k items are selected or candidates exhausted.

    Time complexity: O(k × n × d) where n=candidates, d=embedding dim.
    For k=5, n=20, d=384 this is negligible.

    mmr_lambda=0.7: 70% relevance, 30% diversity. λ=1.0 degenerates to pure relevance;
    λ=0.0 gives pure diversity (picks maximally dissimilar docs regardless of relevance).
    """
    if not candidates:
        return []

    # Embed all candidate contents
    texts = [c["content"] for c in candidates]
    embeddings = model.encode(texts, normalize_embeddings=True)

    selected_indices = []
    selected_embeddings = []

    for _ in range(min(k, len(candidates))):
        best_idx = None
        best_score = float("-inf")

        for i, (emb, cand) in enumerate(zip(embeddings, candidates)):
            if i in selected_indices:
                continue

            # Relevance to query
            rel = float(np.dot(emb, query_vector))

            # Max similarity to already-selected docs
            if selected_embeddings:
                max_sim = max(float(np.dot(emb, sel_emb)) for sel_emb in selected_embeddings)
            else:
                max_sim = 0.0

            mmr = mmr_lambda * rel - (1 - mmr_lambda) * max_sim

            if mmr > best_score:
                best_score = mmr
                best_idx = i

        if best_idx is not None:
            selected_indices.append(best_idx)
            selected_embeddings.append(embeddings[best_idx])

    return [candidates[i] for i in selected_indices]


# ──────────────────────────────────────────────
# Context assembly
# ──────────────────────────────────────────────

def assemble_context(
    query: str,
    model: SentenceTransformer,
    collection,
    k_retrieve: int = 20,
    k_final: int = 5,
    alpha: float = 0.6,
    beta: float = 0.25,
    gamma: float = 0.15,
    use_mmr: bool = True,
    max_tokens_per_chunk: int = 200,
    metadata_filter=None,
) -> Dict[str, Any]:
    """
    Full context assembly pipeline:
    1. Retrieve k_retrieve candidates from Weaviate.
    2. Score each by composite(relevance, recency, authority).
    3. Optionally apply MMR to remove redundant chunks.
    4. Format into a structured context block.

    Returns a dict with the assembled context string + metadata for observability.

    INTERVIEW NOTE on k_retrieve=20, k_final=5:
    - We retrieve 4x what we'll use. This gives the composite scorer and MMR room
      to reorder and filter. If k_retrieve == k_final, there's nothing to reorder.
    - max_tokens_per_chunk=200 truncates long chunks. In production you'd use a
      proper tokenizer (tiktoken for OpenAI). Here we approximate: 1 word ≈ 1.3 tokens.
    """
    q_vec = model.encode(query, normalize_embeddings=True)

    # 1. Retrieve candidates from Weaviate
    kwargs = dict(
        near_vector=q_vec.tolist(),
        limit=k_retrieve,
        return_properties=["doc_id", "title", "content", "author", "domain",
                           "subdomain", "year", "citation_count", "is_peer_reviewed"],
        return_metadata=wvc.query.MetadataQuery(distance=True, certainty=True),
    )
    if metadata_filter is not None:
        kwargs["filters"] = metadata_filter

    response = collection.query.near_vector(**kwargs)

    candidates = []
    for obj in response.objects:
        p = obj.properties
        # distance → similarity: similarity = 1 - distance (for cosine)
        similarity = max(0.0, 1.0 - (obj.metadata.distance or 0.0))
        candidates.append({**p, "similarity": similarity})

    if not candidates:
        return {"context": "", "chunks": [], "query": query}

    # 2. Composite scoring
    max_citations = max(c.get("citation_count", 0) or 0 for c in candidates)
    for c in candidates:
        c["composite_score"] = composite_score(
            relevance=c["similarity"],
            year=c.get("year", 2015),
            citation_count=c.get("citation_count", 0) or 0,
            max_citations=max_citations,
            alpha=alpha, beta=beta, gamma=gamma,
        )

    # Sort by composite score before MMR
    candidates.sort(key=lambda x: x["composite_score"], reverse=True)

    # 3. MMR deduplication (optional but recommended)
    if use_mmr:
        selected = mmr_select(candidates, q_vec, model, k=k_final)
    else:
        selected = candidates[:k_final]

    # 4. Format context block
    # Most relevant first (lost-in-the-middle mitigation: put best content at start)
    context_parts = []
    for i, chunk in enumerate(selected):
        words = chunk["content"].split()
        max_words = int(max_tokens_per_chunk / 1.3)
        truncated = " ".join(words[:max_words])
        if len(words) > max_words:
            truncated += "..."

        header = (
            f"[Source {i+1}: {chunk.get('domain','?')}/{chunk.get('subdomain','?')} | "
            f"Year: {chunk.get('year','?')} | "
            f"Citations: {chunk.get('citation_count', 0)} | "
            f"Score: {chunk['composite_score']:.3f}]"
        )
        context_parts.append(f"{header}\n{truncated}")

    context_str = "\n\n".join(context_parts)

    return {
        "query": query,
        "context": context_str,
        "chunks": selected,
        "n_retrieved": len(candidates),
        "n_final": len(selected),
        "scoring_weights": {"alpha": alpha, "beta": beta, "gamma": gamma},
    }


def format_for_prompt(assembled: Dict) -> str:
    """Wrap the assembled context in a standard RAG prompt shell."""
    return (
        f"You are a research assistant. Answer the question using ONLY the provided sources.\n\n"
        f"SOURCES:\n{assembled['context']}\n\n"
        f"QUESTION: {assembled['query']}\n\n"
        f"ANSWER:"
    )


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("TASK 7: CONTEXT ASSEMBLY (RELEVANCE + RECENCY + MMR)")
    print("=" * 60)

    client = build_weaviate_index()
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    collection = client.collections.get(COLLECTION_NAME)

    test_queries = [
        "How do attention mechanisms work in transformer models?",
        "What are the latest developments in CRISPR gene editing?",
        "Explain differential privacy in machine learning systems",
    ]

    for query in test_queries:
        print(f"\n{'─'*60}")
        print(f"Query: {query}")

        # With MMR + composite scoring
        assembled = assemble_context(query, model, collection, use_mmr=True)
        print(f"Retrieved: {assembled['n_retrieved']} → selected: {assembled['n_final']}")
        for i, c in enumerate(assembled["chunks"]):
            print(
                f"  [{i+1}] composite={c['composite_score']:.3f} "
                f"(rel={c['similarity']:.3f}, yr={c.get('year')}, cit={c.get('citation_count',0)}) "
                f"| {c.get('domain')}/{c.get('subdomain')}"
            )

        print("\nAssembled prompt head (first 300 chars):")
        prompt = format_for_prompt(assembled)
        print(prompt[:300] + "...")

    client.close()
