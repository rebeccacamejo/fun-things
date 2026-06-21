"""
Run all four tasks in sequence.
"""
import subprocess, sys

tasks = [
    ("Task 1: Naive RAG", "task1_naive_rag.py"),
    ("Task 2: Hybrid Search", "task2_hybrid_search.py"),
    ("Task 3: Semantic Chunker", "task3_semantic_chunker.py"),
    ("Task 4: Reranker Comparison", "task4_reranker_comparison.py"),
]

for title, script in tasks:
    print(f"\n{'#'*60}")
    print(f"# {title}")
    print(f"{'#'*60}\n")
    result = subprocess.run([sys.executable, script], capture_output=False)
    if result.returncode != 0:
        print(f"[ERROR] {script} failed with code {result.returncode}")
        sys.exit(result.returncode)
