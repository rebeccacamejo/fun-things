"""
Task 6: Pre-filter vs post-filter retrieval — implementation and benchmark.

INTERVIEW DECISIONS:

PRE-FILTER vs POST-FILTER — what's the difference?

POST-FILTER (naive):
  1. Run vector search across ALL documents → top-k results.
  2. Discard results that don't match the metadata filter.
  Problem: if the filter is selective (e.g., only 5% of docs match), you may get
  zero results — you asked for k=10 but all 10 came from the wrong domain.
  Also wastes compute: scores docs that will be thrown away.

PRE-FILTER (correct):
  1. Apply the metadata filter FIRST → candidate set.
  2. Run vector search ONLY within that candidate set.
  Result: you always get up to k relevant results. No wasted scoring.

WHY THIS MATTERS:
  Weaviate supports pre-filtering natively via the `filters` parameter on
  `near_vector` queries. The filter is pushed down to the HNSW graph traversal.
  This is called "filtered HNSW" — the index prunes branches that violate the filter.

  However, filtered HNSW has a known accuracy degradation when the filter is very
  selective (e.g., <1% of docs match). Weaviate mitigates this by switching to a
  flat search over the filtered subset when the candidate set is small.

BENCHMARK DESIGN:
  - 5 filter scenarios: broad (domain), medium (domain + year range),
    narrow (domain + subdomain + peer_reviewed), numeric range (citation_count),
    combined (multiple conditions).
  - For each scenario, measure: result count, latency, and relevance score.
  - Run each scenario with pre-filter and post-filter, compare.
"""

import time
import json
import weaviate
import weaviate.classes as wvc
from weaviate.classes.query import Filter
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any, Tuple
from task5_weaviate_ingest import build_weaviate_index, COLLECTION_NAME

# ──────────────────────────────────────────────
# Filter scenarios
# ──────────────────────────────────────────────

FILTER_SCENARIOS = [
    {
        "name": "broad_domain",
        "description": "Single domain filter (~200/1000 docs)",
        "query": "attention mechanism and sequence modeling",
        "filter": lambda: Filter.by_property("domain").equal("technology"),
    },
    {
        "name": "medium_domain_year",
        "description": "Domain + recent years (~60/1000 docs)",
        "query": "machine learning model training",
        "filter": lambda: (
            Filter.by_property("domain").equal("technology") &
            Filter.by_property("year").greater_or_equal(2022)
        ),
    },
    {
        "name": "narrow_peer_reviewed",
        "description": "Subdomain + peer reviewed (~30/1000 docs)",
        "query": "deep learning optimization gradient",
        "filter": lambda: (
            Filter.by_property("subdomain").equal("machine_learning") &
            Filter.by_property("is_peer_reviewed").equal(True)
        ),
    },
    {
        "name": "numeric_high_citation",
        "description": "High citation count (>50) — ~15% of docs",
        "query": "neural network architecture performance",
        "filter": lambda: Filter.by_property("citation_count").greater_than(50),
    },
    {
        "name": "combined_strict",
        "description": "3-way filter: science + peer_reviewed + year>=2020 (~90/1000)",
        "query": "experimental results and statistical significance",
        "filter": lambda: (
            Filter.by_property("domain").equal("science") &
            Filter.by_property("is_peer_reviewed").equal(True) &
            Filter.by_property("year").greater_or_equal(2020)
        ),
    },
]


# ──────────────────────────────────────────────
# Retrieval implementations
# ──────────────────────────────────────────────

def pre_filter_retrieve(
    collection,
    query_vector: List[float],
    weaviate_filter,
    k: int = 10,
) -> Tuple[List[Dict], float]:
    """
    INTERVIEW WALKTHROUGH:
    Weaviate applies the filter DURING HNSW traversal — it only visits nodes that
    satisfy the filter condition. The query planner estimates the filter selectivity
    and may fall back to a brute-force scan of the filtered subset if too few nodes
    pass the filter (avoids HNSW accuracy cliff for very selective filters).

    This is the correct approach: you always get up to k results from within the
    valid candidate set.
    """
    t0 = time.perf_counter()
    response = collection.query.near_vector(
        near_vector=query_vector,
        limit=k,
        filters=weaviate_filter,
        return_properties=["doc_id", "title", "domain", "subdomain", "year",
                           "is_peer_reviewed", "citation_count"],
        return_metadata=wvc.query.MetadataQuery(distance=True),
    )
    latency = time.perf_counter() - t0
    results = [
        {**obj.properties, "distance": obj.metadata.distance}
        for obj in response.objects
    ]
    return results, latency


def post_filter_retrieve(
    collection,
    query_vector: List[float],
    python_filter_fn,
    k_retrieve: int = 100,
    k_final: int = 10,
) -> Tuple[List[Dict], float]:
    """
    INTERVIEW WALKTHROUGH:
    We retrieve a wide k_retrieve=100 results (no filter), then apply the filter
    in Python and truncate to k_final=10.

    Problems with this approach:
    1. If filter selectivity is 5% and we retrieve 100 docs, expected matching = 5.
       We asked for k_final=10 but may return only 5.
    2. We score 100 docs to keep 10 — 90% of compute is wasted.
    3. k_retrieve must be tuned per filter selectivity. There's no good default.

    We use k_retrieve=100 (10x k_final) as a common heuristic. Real systems use
    k_retrieve = min(total_docs, k_final / expected_selectivity), which requires
    knowing the selectivity in advance.
    """
    t0 = time.perf_counter()
    response = collection.query.near_vector(
        near_vector=query_vector,
        limit=k_retrieve,
        return_properties=["doc_id", "title", "domain", "subdomain", "year",
                           "is_peer_reviewed", "citation_count"],
        return_metadata=wvc.query.MetadataQuery(distance=True),
    )
    latency = time.perf_counter() - t0

    all_results = [
        {**obj.properties, "distance": obj.metadata.distance}
        for obj in response.objects
    ]

    filtered = [r for r in all_results if python_filter_fn(r)]
    return filtered[:k_final], latency


# Python-side filter functions (mirrors the Weaviate filter conditions)
PYTHON_FILTERS = {
    "broad_domain":        lambda r: r["domain"] == "technology",
    "medium_domain_year":  lambda r: r["domain"] == "technology" and r["year"] >= 2022,
    "narrow_peer_reviewed": lambda r: r["subdomain"] == "machine_learning" and r["is_peer_reviewed"],
    "numeric_high_citation": lambda r: r["citation_count"] > 50,
    "combined_strict":     lambda r: r["domain"] == "science" and r["is_peer_reviewed"] and r["year"] >= 2020,
}


# ──────────────────────────────────────────────
# Benchmark runner
# ──────────────────────────────────────────────

def run_benchmark(client: weaviate.WeaviateClient, model: SentenceTransformer, n_runs: int = 5) -> Dict:
    """
    Run each scenario n_runs times, take median latency to reduce jitter.

    INTERVIEW NOTE on median vs mean:
    - First run always has a cold cache (embedding model load, OS page cache).
      Mean would be skewed by the cold start. Median is more representative of
      steady-state latency.
    - n_runs=5 is enough to get a stable median without making the benchmark slow.
    """
    collection = client.collections.get(COLLECTION_NAME)
    benchmark_results = []

    for scenario in FILTER_SCENARIOS:
        name = scenario["name"]
        query = scenario["query"]
        weaviate_filter = scenario["filter"]()
        python_filter_fn = PYTHON_FILTERS[name]

        q_vec = model.encode(query, normalize_embeddings=True).tolist()

        pre_latencies = []
        post_latencies = []
        pre_result_counts = []
        post_result_counts = []

        for run in range(n_runs):
            pre_results, pre_lat = pre_filter_retrieve(collection, q_vec, weaviate_filter)
            post_results, post_lat = post_filter_retrieve(collection, q_vec, python_filter_fn)
            pre_latencies.append(pre_lat)
            post_latencies.append(post_lat)
            pre_result_counts.append(len(pre_results))
            post_result_counts.append(len(post_results))

        # Sort and take median
        pre_latencies.sort()
        post_latencies.sort()
        mid = n_runs // 2

        # Final retrieval for quality comparison
        pre_final, _ = pre_filter_retrieve(collection, q_vec, weaviate_filter)
        post_final, _ = post_filter_retrieve(collection, q_vec, python_filter_fn)

        result = {
            "scenario": name,
            "description": scenario["description"],
            "query": query,
            "pre_filter": {
                "median_latency_ms": round(pre_latencies[mid] * 1000, 2),
                "result_count": pre_result_counts[mid],
                "top_result": pre_final[0]["title"][:60] if pre_final else "N/A",
                "top_distance": round(pre_final[0]["distance"], 4) if pre_final else None,
            },
            "post_filter": {
                "median_latency_ms": round(post_latencies[mid] * 1000, 2),
                "result_count": post_result_counts[mid],
                "top_result": post_final[0]["title"][:60] if post_final else "N/A",
                "top_distance": round(post_final[0]["distance"], 4) if post_final else None,
            },
            "latency_speedup": round(post_latencies[mid] / max(pre_latencies[mid], 1e-9), 2),
            "result_delta": pre_result_counts[mid] - post_result_counts[mid],
        }
        benchmark_results.append(result)
        print(f"  [{name}] pre={result['pre_filter']['median_latency_ms']}ms / {result['pre_filter']['result_count']} results  |  post={result['post_filter']['median_latency_ms']}ms / {result['post_filter']['result_count']} results")

    return {"n_runs": n_runs, "scenarios": benchmark_results}


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("TASK 6: PRE-FILTER vs POST-FILTER BENCHMARK")
    print("=" * 60)

    client = build_weaviate_index()
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    print("\nRunning benchmark (5 runs per scenario)...")
    results = run_benchmark(client, model)

    print(f"\n{'='*60}")
    print("BENCHMARK SUMMARY")
    print(f"{'='*60}")
    print(f"{'Scenario':<25} {'Pre(ms)':>8} {'Post(ms)':>9} {'Speedup':>8} {'Pre#':>5} {'Post#':>6} {'Gap':>5}")
    print("-" * 70)
    for s in results["scenarios"]:
        pre = s["pre_filter"]
        post = s["post_filter"]
        gap = s["result_delta"]
        speedup = s["latency_speedup"]
        marker = "✓" if speedup >= 1.0 else "✗"
        print(
            f"{marker} {s['scenario']:<23} {pre['median_latency_ms']:>8.1f} {post['median_latency_ms']:>9.1f} "
            f"{speedup:>7.1f}x {pre['result_count']:>5} {post['result_count']:>6} {gap:>+5}"
        )

    with open("task6_benchmark.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nFull results saved to task6_benchmark.json")
    client.close()
