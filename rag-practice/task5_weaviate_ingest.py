"""
Task 5: Stand up Weaviate locally (via Docker), ingest 1k docs with rich metadata.

INTERVIEW DECISIONS:

WHY WEAVIATE OVER FAISS?
- FAISS is a pure vector index — no concept of objects, metadata, or filtering.
  You'd need to build that layer yourself (store metadata in a sidecar dict, etc.).
- Weaviate is a full vector database: each object has properties (text, author, date,
  topic, etc.), a vector, and a UUID. Metadata lives alongside the vector — no sidecar.
- Weaviate supports hybrid search (BM25 + vector) natively, pre-filtering, and
  GraphQL/gRPC query APIs. It's production-grade, not a research lib.

WHY DOCKER FOR LOCAL?
- Weaviate is written in Go and requires a running server process.
  Docker is the official recommended local setup: one `docker run` and it's up.
- We use the embedded client (weaviate.connect_to_local()) which assumes the server
  is already running at localhost:8080 — separated from the ingestion logic.

DOCUMENT DESIGN — 1k docs with metadata:
- 1000 is the minimum to make filtering benchmarks meaningful. At 50 docs,
  pre-filter vs post-filter produce identical results. At 1k with a selective filter
  (e.g., domain="science", year>=2023) the difference becomes measurable.
- Each doc has: content, title, author, domain, subdomain, year, month, word_count,
  is_peer_reviewed, citation_count. This gives us both categorical (domain) and
  numeric (year, citation_count) filter axes for Task 6.

SCHEMA DESIGN:
- I define a single collection "ResearchDoc" with explicit property types.
- Using `vectorizer_config=None` means we supply our own vectors at ingest time
  (from sentence-transformers). Alternative: use Weaviate's built-in vectorizers
  (text2vec-openai, text2vec-cohere) which vectorize server-side. I prefer client-side
  for reproducibility — same model as Tasks 1-4.

BATCH INGESTION:
- weaviate-client v4 uses `collection.data.insert_many()` with a batch context.
  We batch in groups of 100 to avoid memory spikes and get progress visibility.
- Errors in one batch don't abort the whole ingest — we log and continue.
"""

import weaviate
import weaviate.classes as wvc
from weaviate.classes.config import Configure, Property, DataType
from sentence_transformers import SentenceTransformer
from faker import Faker
import random
import time
import json
from typing import List, Dict, Any

fake = Faker()
random.seed(42)

# ──────────────────────────────────────────────
# Document generation — 1000 realistic research docs
# ──────────────────────────────────────────────

DOMAINS = {
    "science": ["physics", "biology", "chemistry", "neuroscience", "astronomy"],
    "technology": ["machine_learning", "security", "systems", "databases", "networking"],
    "medicine": ["oncology", "cardiology", "genomics", "epidemiology", "pharmacology"],
    "social_science": ["economics", "psychology", "sociology", "political_science", "linguistics"],
    "humanities": ["history", "philosophy", "literature", "art_history", "archaeology"],
}

TOPIC_SENTENCES = {
    # Science
    "physics": [
        "The interaction between quantum fields at high energies produces observable particle resonances.",
        "Gravitational wave detectors measure spacetime curvature changes on the order of 10^-21 meters.",
        "Topological insulators conduct electricity on their surface while remaining insulating in bulk.",
        "Bose-Einstein condensates form when particles cooled near absolute zero occupy the same quantum state.",
        "The Standard Model describes three of the four fundamental forces but excludes gravity.",
    ],
    "biology": [
        "Telomere shortening during cell division is associated with cellular aging and senescence.",
        "The complement system is a cascade of proteins that enhances antibody-mediated immune responses.",
        "Horizontal gene transfer allows bacteria to acquire resistance genes from unrelated species.",
        "Protein folding is guided by hydrophobic collapse and secondary structure formation.",
        "Circadian rhythms are regulated by transcription-translation feedback loops involving clock genes.",
    ],
    "chemistry": [
        "Transition metal catalysts facilitate C-H bond activation under mild reaction conditions.",
        "Supramolecular chemistry exploits non-covalent interactions to build functional molecular architectures.",
        "Flow chemistry enables safer handling of exothermic reactions through continuous processing.",
        "Computational chemistry predicts reaction pathways and transition state geometries ab initio.",
        "Photocatalysis harnesses light energy to drive thermodynamically unfavorable chemical transformations.",
    ],
    "neuroscience": [
        "Long-term potentiation at synapses underlies memory formation and is dependent on NMDA receptor activation.",
        "Optogenetics allows precise control of specific neuron populations using light-sensitive proteins.",
        "The default mode network activates during rest and is implicated in self-referential processing.",
        "Glial cells regulate synaptic transmission and contribute to neuroinflammatory responses.",
        "Cortical oscillations at different frequencies coordinate information transfer across brain regions.",
    ],
    "astronomy": [
        "Exoplanet atmospheric characterization via transmission spectroscopy reveals chemical composition.",
        "Fast radio bursts are millisecond-duration radio pulses of extragalactic origin whose source remains debated.",
        "Dark energy is inferred from the accelerating expansion of the universe measured via Type Ia supernovae.",
        "Stellar nucleosynthesis in massive stars produces elements heavier than iron through the r-process.",
        "The cosmic microwave background encodes density perturbations from 380,000 years after the Big Bang.",
    ],
    # Technology
    "machine_learning": [
        "Attention mechanisms allow models to weigh the importance of different input tokens dynamically.",
        "Gradient descent optimization converges faster with adaptive learning rate schedules.",
        "Contrastive learning creates representations by maximizing agreement between augmented views.",
        "Graph neural networks propagate information across node neighborhoods via message passing.",
        "Mixture-of-experts architectures activate sparse subnetworks per input, improving efficiency.",
    ],
    "security": [
        "Memory-safe languages eliminate entire classes of buffer overflow and use-after-free vulnerabilities.",
        "Differential privacy adds calibrated noise to query results to prevent individual re-identification.",
        "Homomorphic encryption enables computation on encrypted data without decryption.",
        "Fuzzing automatically generates malformed inputs to discover unexpected program behaviors.",
        "Certificate transparency logs provide a publicly auditable record of issued TLS certificates.",
    ],
    "systems": [
        "Lock-free data structures use atomic compare-and-swap operations to avoid contention.",
        "Write-ahead logging ensures database durability by persisting changes before modifying data pages.",
        "NUMA-aware memory allocation reduces cross-socket latency in multi-processor systems.",
        "Kernel bypass networking (DPDK, io_uring) reduces latency by eliminating system call overhead.",
        "Consistent hashing minimizes key remapping when nodes are added or removed from a distributed ring.",
    ],
    "databases": [
        "Column-oriented storage improves analytical query performance by reading only relevant attributes.",
        "MVCC allows readers and writers to proceed concurrently without locking by maintaining multiple row versions.",
        "B-tree indexes support both point lookups and range scans with O(log n) complexity.",
        "Vectorized query execution processes multiple rows per CPU instruction using SIMD operations.",
        "Bloom filters reduce unnecessary disk lookups in LSM-tree storage engines like RocksDB.",
    ],
    "networking": [
        "QUIC multiplexes streams over UDP to eliminate head-of-line blocking inherent in TCP.",
        "BGP is the inter-domain routing protocol that governs how traffic flows across the public internet.",
        "Content delivery networks cache assets at edge locations to reduce latency for geographically dispersed users.",
        "Software-defined networking decouples the control plane from the data plane for programmable routing.",
        "TCP slow start and congestion avoidance algorithms prevent network collapse under load.",
    ],
    # Medicine
    "oncology": [
        "Immune checkpoint inhibitors block PD-1 and CTLA-4 pathways, restoring T-cell antitumor activity.",
        "Tumor mutational burden correlates with response to immunotherapy across multiple cancer types.",
        "CAR-T cell therapy engineers patient T-cells to express chimeric antigen receptors targeting tumor antigens.",
        "Liquid biopsies detect circulating tumor DNA to monitor treatment response non-invasively.",
        "Synthetic lethality exploits genetic vulnerabilities in cancer cells while sparing normal tissue.",
    ],
    "cardiology": [
        "Atherosclerosis involves the accumulation of lipid-laden plaques within arterial walls.",
        "Cardiac resynchronization therapy improves outcomes in heart failure with left bundle branch block.",
        "PCSK9 inhibitors dramatically lower LDL cholesterol by preventing LDL receptor degradation.",
        "Atrial fibrillation increases stroke risk fivefold through thrombus formation in the left atrial appendage.",
        "High-sensitivity troponin assays enable earlier rule-in and rule-out of acute myocardial infarction.",
    ],
    "genomics": [
        "Whole-genome sequencing identifies pathogenic variants at single-nucleotide resolution.",
        "Polygenic risk scores aggregate thousands of common variants to predict complex disease susceptibility.",
        "Epigenome-wide association studies link DNA methylation patterns to disease states.",
        "Long-read sequencing resolves structural variants and repeat expansions missed by short-read methods.",
        "Functional annotation of non-coding variants remains a key challenge in genome-wide association studies.",
    ],
    "epidemiology": [
        "Mendelian randomization uses genetic variants as instrumental variables to infer causal effects.",
        "The Bradford Hill criteria provide a framework for inferring causation from observational associations.",
        "Herd immunity thresholds depend on the basic reproduction number R0 of the pathogen.",
        "Syndromic surveillance monitors emergency department data for early outbreak detection.",
        "Retrospective cohort studies reconstruct exposures from historical records to study disease incidence.",
    ],
    "pharmacology": [
        "Pharmacokinetics describes drug absorption, distribution, metabolism, and excretion over time.",
        "Cytochrome P450 enzymes in the liver metabolize most drugs and are the site of many drug interactions.",
        "The therapeutic index is the ratio of the toxic dose to the effective dose, measuring drug safety margin.",
        "Receptor occupancy theory relates drug concentration to pharmacological effect via binding affinity.",
        "Prodrugs are pharmacologically inactive compounds that are metabolized in vivo to active forms.",
    ],
    # Social Science
    "economics": [
        "Mechanism design engineers incentive structures to achieve socially optimal outcomes.",
        "Behavioral economics documents systematic deviations from rational choice theory.",
        "Network effects create winner-take-most dynamics in platform markets.",
        "Central bank forward guidance shapes market expectations of future interest rate paths.",
        "Gini coefficients measure income inequality on a scale from 0 (perfect equality) to 1.",
    ],
    "psychology": [
        "Working memory capacity predicts fluid intelligence and academic achievement across age groups.",
        "Cognitive reappraisal reduces negative affect by reinterpreting the meaning of emotional stimuli.",
        "Social identity theory explains intergroup conflict through in-group favoritism mechanisms.",
        "Longitudinal studies track psychological development across the lifespan more reliably than cross-sectional designs.",
        "Executive function deficits are implicated in ADHD, addiction, and prefrontal cortex injury.",
    ],
    "sociology": [
        "Social capital refers to the networks, norms, and trust that facilitate collective action.",
        "Structural functionalism analyzes social institutions in terms of their contributions to social stability.",
        "Intersectionality examines how overlapping social identities create compounded forms of discrimination.",
        "Urbanization concentrates economic activity but also amplifies inequality and housing insecurity.",
        "Survey methodology affects response rates and data quality through question wording and ordering effects.",
    ],
    "political_science": [
        "Electoral systems shape party fragmentation and coalition formation in parliamentary democracies.",
        "Veto players theory predicts policy stability based on the number of actors whose agreement is required.",
        "Democratic backsliding occurs when elected governments gradually erode institutional checks and balances.",
        "Principal-agent problems arise when legislators cannot perfectly monitor bureaucratic implementation.",
        "International norm diffusion spreads governance standards across states through socialization processes.",
    ],
    "linguistics": [
        "Chomsky's universal grammar hypothesis posits an innate language acquisition device in humans.",
        "Phonological alternations result from assimilation processes where sounds adapt to neighboring segments.",
        "Code-switching between languages within a conversation follows systematic grammatical constraints.",
        "Language contact produces borrowing, calques, and creole languages in multilingual communities.",
        "Corpus linguistics uses large text collections to empirically study language use and frequency.",
    ],
    # Humanities
    "history": [
        "Primary source analysis requires contextualizing documents within their political and social milieu.",
        "The demographic collapse following European contact with the Americas reshaped indigenous civilizations.",
        "Historiography examines how historical narratives are constructed, contested, and revised over time.",
        "Trade networks in the ancient world facilitated the diffusion of metallurgical techniques.",
        "Periodization imposes artificial boundaries on continuous historical processes for analytical convenience.",
    ],
    "philosophy": [
        "The mind-body problem concerns the relationship between mental states and physical brain processes.",
        "Epistemology investigates the nature, sources, and limits of human knowledge.",
        "Consequentialist ethics evaluates actions solely by their outcomes and effects on overall welfare.",
        "The trolley problem is a thought experiment that probes intuitions about permissible harm.",
        "Phenomenology examines the structure of first-person conscious experience from within.",
    ],
    "literature": [
        "Narratology analyzes the structures and techniques through which stories are told.",
        "Postcolonial criticism examines the cultural legacies of colonialism in literature and discourse.",
        "Intertextuality refers to the ways texts reference, absorb, and transform prior literary works.",
        "Stream of consciousness techniques represent the continuous flow of a character's inner thoughts.",
        "The unreliable narrator withholds or distorts information, requiring the reader to read against the text.",
    ],
    "art_history": [
        "Iconography decodes the symbolic meaning of visual motifs within their historical and cultural context.",
        "Provenance research traces the ownership history of artworks to establish authenticity and legal title.",
        "The Renaissance saw a recovery of classical forms combined with new interest in naturalistic representation.",
        "Formalist criticism focuses on the intrinsic visual properties of artworks independent of context.",
        "The museum as institution shapes how artworks are classified, displayed, and valued culturally.",
    ],
    "archaeology": [
        "Stratigraphy uses the layering of soil and deposits to establish the relative chronology of sites.",
        "Radiocarbon dating measures the decay of carbon-14 to determine the age of organic materials.",
        "Experimental archaeology reconstructs ancient technologies to test hypotheses about past behavior.",
        "Remote sensing techniques including LiDAR reveal buried structures invisible at ground level.",
        "Faunal assemblages from excavation sites provide evidence of diet, trade, and environmental change.",
    ],
}

def _get_sentences(subdomain: str) -> List[str]:
    # Every subdomain now has an explicit entry — no fallback needed.
    # Kept as a safety net with a generic cross-domain fallback.
    sentences = TOPIC_SENTENCES.get(subdomain, TOPIC_SENTENCES["history"])
    return random.choices(sentences, k=random.randint(4, 8))

def generate_1k_documents() -> List[Dict[str, Any]]:
    """
    Generate 1000 synthetic research documents with realistic metadata.

    INTERVIEW NOTE: I seed the RNG for reproducibility — the same 1000 docs
    are generated on every run, making benchmarks comparable across runs.
    Each doc gets a UUID-style id so Weaviate can reference it externally.
    """
    docs = []
    domain_list = list(DOMAINS.keys())

    for i in range(1000):
        domain = random.choice(domain_list)
        subdomain = random.choice(DOMAINS[domain])
        sentences = _get_sentences(subdomain)
        content = " ".join(sentences)

        year = random.randint(2015, 2024)
        month = random.randint(1, 12)

        docs.append({
            "doc_id": i,
            "title": fake.sentence(nb_words=random.randint(5, 12)).rstrip("."),
            "content": content,
            "author": fake.name(),
            "domain": domain,
            "subdomain": subdomain,
            "year": year,
            "month": month,
            "word_count": len(content.split()),
            "is_peer_reviewed": random.random() > 0.3,  # 70% peer reviewed
            "citation_count": int(random.expovariate(1 / 25)),  # exponential, avg ~25
            "journal": fake.company() + " Journal",
        })

    print(f"Generated {len(docs)} documents")
    return docs


# ──────────────────────────────────────────────
# Weaviate setup
# ──────────────────────────────────────────────

COLLECTION_NAME = "ResearchDoc"

def get_weaviate_client():
    """Connect to local Weaviate (Docker on localhost:8080)."""
    client = weaviate.connect_to_local(
        host="localhost",
        port=8080,
        grpc_port=50051,
    )
    return client


def create_schema(client: weaviate.WeaviateClient):
    """
    Define the ResearchDoc collection.

    INTERVIEW NOTE on schema design:
    - I set vectorizer_config=None (no built-in vectorizer) and supply vectors manually.
      This gives full control over the embedding model.
    - Properties are typed explicitly. Weaviate uses the type at index time for
      filtering: TEXT properties get BM25-indexed, INT/NUMBER get range filters,
      BOOL gets equality filters.
    - vector_index_config=Configure.VectorIndex.hnsw() uses HNSW (Hierarchical
      Navigable Small World), which is the production-standard approximate nearest
      neighbor algorithm. At 1k docs, flat exact search would also be fine, but
      HNSW is a better habit to demonstrate.
    """
    if client.collections.exists(COLLECTION_NAME):
        print(f"Collection '{COLLECTION_NAME}' already exists — skipping creation.")
        return

    client.collections.create(
        name=COLLECTION_NAME,
        description="Research documents with metadata for RAG practice",
        vectorizer_config=wvc.config.Configure.Vectorizer.none(),
        vector_index_config=wvc.config.Configure.VectorIndex.hnsw(
            distance_metric=wvc.config.VectorDistances.COSINE,
        ),
        properties=[
            wvc.config.Property(name="doc_id",         data_type=wvc.config.DataType.INT),
            wvc.config.Property(name="title",          data_type=wvc.config.DataType.TEXT),
            wvc.config.Property(name="content",        data_type=wvc.config.DataType.TEXT),
            wvc.config.Property(name="author",         data_type=wvc.config.DataType.TEXT),
            wvc.config.Property(name="domain",         data_type=wvc.config.DataType.TEXT),
            wvc.config.Property(name="subdomain",      data_type=wvc.config.DataType.TEXT),
            wvc.config.Property(name="year",           data_type=wvc.config.DataType.INT),
            wvc.config.Property(name="month",          data_type=wvc.config.DataType.INT),
            wvc.config.Property(name="word_count",     data_type=wvc.config.DataType.INT),
            wvc.config.Property(name="is_peer_reviewed", data_type=wvc.config.DataType.BOOL),
            wvc.config.Property(name="citation_count", data_type=wvc.config.DataType.INT),
            wvc.config.Property(name="journal",        data_type=wvc.config.DataType.TEXT),
        ],
    )
    print(f"Created collection '{COLLECTION_NAME}'")


def ingest_documents(client: weaviate.WeaviateClient, docs: List[Dict], model: SentenceTransformer, batch_size: int = 100):
    """
    Embed and insert all documents in batches.

    INTERVIEW NOTE on batching:
    - weaviate-client v4 uses insert_many() which sends one gRPC call per batch.
      Batching at 100 balances throughput vs memory. Smaller batches = more round trips.
      Larger batches = higher peak memory for embeddings.
    - We embed the entire batch at once (model.encode on a list) — much faster than
      encoding one doc at a time due to GPU/CPU parallelism in the transformer.
    - Each DataObject pairs properties with its pre-computed vector.
    """
    collection = client.collections.get(COLLECTION_NAME)
    total_inserted = 0
    errors = 0

    for batch_start in range(0, len(docs), batch_size):
        batch = docs[batch_start : batch_start + batch_size]
        texts = [doc["content"] for doc in batch]

        # Batch embed
        vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

        objects = [
            wvc.data.DataObject(
                properties={k: v for k, v in doc.items() if k != "doc_id"},
                vector=vectors[i].tolist(),
            )
            for i, doc in enumerate(batch)
        ]

        response = collection.data.insert_many(objects)

        batch_errors = len(response.errors) if response.errors else 0
        errors += batch_errors
        total_inserted += len(batch) - batch_errors

        print(
            f"  Batch {batch_start // batch_size + 1:3d}/{len(docs) // batch_size}: "
            f"+{len(batch) - batch_errors} docs | total={total_inserted} | errors={errors}"
        )

    return total_inserted, errors


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────

def build_weaviate_index() -> weaviate.WeaviateClient:
    """Idempotent: if collection already has 1k docs, skip ingestion."""
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    client = get_weaviate_client()
    create_schema(client)

    collection = client.collections.get(COLLECTION_NAME)
    count = collection.aggregate.over_all(total_count=True).total_count

    if count and count >= 1000:
        print(f"Collection already has {count} docs — skipping ingestion.")
        return client

    docs = generate_1k_documents()
    print(f"\nIngesting {len(docs)} documents into Weaviate...")
    t0 = time.perf_counter()
    inserted, errors = ingest_documents(client, docs, model)
    elapsed = time.perf_counter() - t0

    print(f"\nIngestion complete: {inserted} docs in {elapsed:.1f}s ({inserted/elapsed:.0f} docs/sec) | {errors} errors")
    return client


if __name__ == "__main__":
    print("=" * 60)
    print("TASK 5: WEAVIATE LOCAL + 1K DOC INGEST")
    print("=" * 60)
    print("\nConnecting to Weaviate (make sure Docker is running)...")

    client = build_weaviate_index()

    # Verify
    collection = client.collections.get(COLLECTION_NAME)
    count = collection.aggregate.over_all(total_count=True).total_count
    print(f"\nVerification: {count} documents in Weaviate")

    # Quick sanity search
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    query = "attention mechanism in transformers"
    q_vec = model.encode(query, normalize_embeddings=True).tolist()

    results = collection.query.near_vector(
        near_vector=q_vec,
        limit=3,
        return_properties=["title", "domain", "subdomain", "year"],
    )
    print(f"\nSanity search for: '{query}'")
    for i, obj in enumerate(results.objects):
        p = obj.properties
        print(f"  [{i+1}] {p['domain']}/{p['subdomain']} ({p['year']}) — {p['title'][:60]}")

    client.close()
