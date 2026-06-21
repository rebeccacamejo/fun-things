"""
Task 1: Naive RAG with LangChain + FAISS on 50 documents.

INTERVIEW DECISIONS:
- "Naive RAG" means: chunk → embed → store in FAISS → retrieve top-k → stuff into prompt.
  No reranking, no hybrid search, no query expansion.
- I use sentence-transformers (all-MiniLM-L6-v2) instead of OpenAI embeddings for two reasons:
  (a) no API key needed, (b) it's the de facto baseline for local RAG benchmarks.
  Swapping to OpenAI is one line change.
- FAISS IndexFlatL2 does exact nearest-neighbor search. For 50 docs this is fine;
  at 1M+ docs you'd switch to IndexIVFFlat or HNSW for approximate search.
- I split by sentence boundary (RecursiveCharacterTextSplitter) not fixed tokens,
  because cutting mid-sentence destroys semantic coherence.
"""

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.schema import Document
from docs.generate_docs import get_documents


def build_naive_rag(chunk_size: int = 200, chunk_overlap: int = 40):
    """
    Build the FAISS index from the 50 documents.

    INTERVIEW NOTE on chunk_size=200, overlap=40:
    - 200 tokens is small enough to preserve topical focus per chunk (avoids topic drift
      within a single chunk), but large enough to give the model useful context.
    - 20% overlap (40/200) prevents an answer from being split across two non-overlapping
      chunks. This is the standard heuristic; real-world tuning requires evaluation.
    """
    raw_docs = get_documents()

    # Wrap strings in LangChain Document objects with metadata
    # Metadata lets you filter by source later — essential for production RAG
    lc_docs = [
        Document(page_content=text, metadata={"doc_id": i, "source": f"doc_{i}"})
        for i, text in enumerate(raw_docs)
    ]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],  # priority order: prefer sentence boundaries
    )
    chunks = splitter.split_documents(lc_docs)
    print(f"[Naive RAG] {len(lc_docs)} docs → {len(chunks)} chunks")

    # Embedding model: all-MiniLM-L6-v2
    # 384-dimensional dense vectors, 80MB model, ~14k tokens/sec on CPU.
    # It's the fastest model that still hits competitive MTEB scores for retrieval.
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},  # cosine sim = dot product when normalized
    )

    # FAISS index: L2 distance on normalized vectors = cosine distance
    vectorstore = FAISS.from_documents(chunks, embeddings)
    print(f"[Naive RAG] FAISS index built with {vectorstore.index.ntotal} vectors")
    return vectorstore, embeddings


def retrieve(vectorstore, query: str, k: int = 3):
    """
    INTERVIEW NOTE on k=3:
    - k=3 is the naive default. More chunks = more context = higher recall but also more noise
      injected into the LLM prompt. Without a reranker, k=3 is a safe starting point.
    - In Task 4 we'll compare with a reranker that lets us raise k safely.
    """
    results = vectorstore.similarity_search_with_score(query, k=k)
    return results


def naive_rag_answer(vectorstore, query: str, k: int = 3) -> str:
    """
    The 'generation' half of RAG — without an LLM call to keep this dependency-free.
    In production you'd pass the retrieved context to an LLM. Here we return the
    retrieved chunks so the pipeline is observable and testable without an API key.
    """
    results = retrieve(vectorstore, query, k)
    context_blocks = []
    for i, (doc, score) in enumerate(results):
        context_blocks.append(
            f"[Chunk {i+1} | score={score:.4f} | source={doc.metadata['source']}]\n"
            f"{doc.page_content}"
        )
    context = "\n\n".join(context_blocks)

    # In a real system: return llm.invoke(f"Context:\n{context}\n\nQuestion: {query}")
    return f"RETRIEVED CONTEXT FOR: '{query}'\n\n{context}"


if __name__ == "__main__":
    print("=" * 60)
    print("TASK 1: NAIVE RAG")
    print("=" * 60)

    vectorstore, _ = build_naive_rag()

    test_queries = [
        "How do black holes form?",
        "What is CRISPR used for?",
        "Explain the transformer architecture in AI",
        "What happened at the Berlin Conference?",
        "How does the carbon cycle work?",
    ]

    for query in test_queries:
        print(f"\n{'─'*50}")
        print(naive_rag_answer(vectorstore, query))
