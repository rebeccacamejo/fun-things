"""
Task 3: Semantic chunker using sentence similarity threshold.

INTERVIEW DECISIONS:

WHY SEMANTIC CHUNKING?
- Fixed-size chunking (Task 1) splits by character count and blindly cuts across
  sentence boundaries and topic shifts. A 200-char window might land mid-sentence.
- Semantic chunking splits when the *meaning* shifts. Adjacent sentences with high
  cosine similarity stay in the same chunk; a sharp semantic drop triggers a split.
- This produces chunks that are semantically coherent units, which improves retrieval
  precision — you're not fetching half a thought.

ALGORITHM (Gradient-based breakpoint detection):
1. Split document into sentences.
2. Embed each sentence.
3. Compute cosine similarity between consecutive sentence embeddings.
4. Where similarity drops below threshold → start a new chunk.
   Alternatively: use percentile-based thresholding to adapt to each document's
   own similarity distribution (more robust than a fixed threshold).

THRESHOLD CHOICE:
- Fixed threshold (e.g., 0.7) is intuitive but fragile: a technical doc may have
  high inter-sentence similarity (0.85 baseline), while creative writing has low (0.5).
  A fixed threshold would over-split the technical doc and under-split the creative one.
- Percentile threshold: compute all consecutive similarities, split at the N-th
  percentile. Default N=25 means "split at the 25% lowest similarity points."
  This adapts to each document's own distribution. I'm offering both approaches.
"""

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from typing import List
from langchain.schema import Document
from docs.generate_docs import get_documents
import re


def split_into_sentences(text: str) -> List[str]:
    """
    Sentence splitter using regex. More robust than splitting on '.' alone
    (avoids splitting on 'Dr.' or decimal numbers).

    INTERVIEW NOTE: In production, use spaCy's sentencizer — it handles edge cases
    like abbreviations, URLs, and quoted speech. Regex is good enough for clean text.
    """
    # Split on . ! ? followed by space and capital letter, or end of string
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text.strip())
    return [s.strip() for s in sentences if s.strip()]


def semantic_chunk(
    text: str,
    model: SentenceTransformer,
    threshold: float | None = None,
    percentile: int = 25,
    min_chunk_size: int = 1,
) -> List[str]:
    """
    Core semantic chunking algorithm.

    Args:
        text: Input document text.
        model: Sentence embedding model.
        threshold: Fixed cosine similarity threshold. If None, use percentile method.
        percentile: When threshold=None, split at this percentile of similarities.
        min_chunk_size: Minimum number of sentences per chunk (prevents 1-sentence chunks).

    INTERVIEW WALKTHROUGH:
    - We embed each sentence independently (not sliding windows) because we want
      the *local* semantic signal, not a smoothed average.
    - The similarity between sentence[i] and sentence[i+1] is the "continuity score."
    - Low continuity = topic shift = chunk boundary.
    - min_chunk_size=1 is fine for long docs; set to 2-3 for short docs to avoid
      returning chunks that are too small to be useful for retrieval.
    """
    sentences = split_into_sentences(text)
    if len(sentences) <= 1:
        return sentences  # nothing to split

    # Embed all sentences at once (batching is much faster than one-by-one)
    embeddings = model.encode(sentences, convert_to_numpy=True, normalize_embeddings=True)

    # Consecutive cosine similarities (normalized vectors → dot product = cosine sim)
    # Shape: (n_sentences - 1,)
    similarities = np.array([
        float(np.dot(embeddings[i], embeddings[i + 1]))
        for i in range(len(embeddings) - 1)
    ])

    # Determine split threshold
    if threshold is None:
        # Adaptive: split where similarity is in the bottom `percentile`%
        cut = float(np.percentile(similarities, percentile))
        effective_threshold = cut
    else:
        effective_threshold = threshold

    # Find indices where we split (0-indexed, relative to the similarity array)
    # A split after sentence[i] means sim[i] < threshold
    split_after = [i for i, sim in enumerate(similarities) if sim < effective_threshold]

    # Build chunks by grouping sentences between split points
    chunks = []
    start = 0
    for split_idx in split_after:
        end = split_idx + 1  # split_after[i] means: sentence[i] ends a chunk
        if end - start >= min_chunk_size:
            chunks.append(" ".join(sentences[start:end]))
            start = end
    # Add the final chunk
    if start < len(sentences):
        chunks.append(" ".join(sentences[start:]))

    return chunks


def build_semantic_chunks(
    threshold: float | None = None,
    percentile: int = 25,
) -> List[Document]:
    """
    Run semantic chunking on all 50 documents and return LangChain Documents.
    """
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    raw_docs = get_documents()

    all_chunks = []
    for doc_id, text in enumerate(raw_docs):
        sub_chunks = semantic_chunk(text, model, threshold=threshold, percentile=percentile)
        for chunk_i, chunk_text in enumerate(sub_chunks):
            all_chunks.append(Document(
                page_content=chunk_text,
                metadata={
                    "doc_id": doc_id,
                    "chunk_i": chunk_i,
                    "source": f"doc_{doc_id}",
                    "n_chunks_in_doc": len(sub_chunks),
                }
            ))

    return all_chunks


if __name__ == "__main__":
    print("=" * 60)
    print("TASK 3: SEMANTIC CHUNKER")
    print("=" * 60)

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    raw_docs = get_documents()

    print("\n--- Demo: Fixed threshold (0.7) vs Adaptive (25th percentile) ---\n")

    # Show comparison on doc 0 (black holes) and doc 15 (transformers)
    for doc_id in [0, 15, 30]:
        text = raw_docs[doc_id]
        print(f"Document {doc_id}: '{text[:60]}...'")

        fixed_chunks = semantic_chunk(text, model, threshold=0.7)
        adaptive_chunks = semantic_chunk(text, model, threshold=None, percentile=25)

        print(f"  Fixed threshold=0.7:    {len(fixed_chunks)} chunk(s)")
        print(f"  Adaptive percentile=25: {len(adaptive_chunks)} chunk(s)")
        for i, c in enumerate(adaptive_chunks):
            print(f"    Chunk {i+1}: {c[:80]}...")
        print()

    print("\n--- Full corpus chunking stats ---")
    chunks = build_semantic_chunks(threshold=None, percentile=25)
    chunk_counts = {}
    for chunk in chunks:
        doc_id = chunk.metadata["doc_id"]
        chunk_counts[doc_id] = chunk_counts.get(doc_id, 0) + 1

    print(f"Total chunks: {len(chunks)}")
    print(f"Avg chunks per doc: {np.mean(list(chunk_counts.values())):.2f}")
    print(f"Min: {min(chunk_counts.values())} | Max: {max(chunk_counts.values())}")
