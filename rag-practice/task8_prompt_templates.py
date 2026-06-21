"""
Task 8: Prompt template library with Chain-of-Thought (CoT) and few-shot examples.

INTERVIEW DECISIONS:

WHY A TEMPLATE LIBRARY?
- Ad-hoc f-strings scattered through RAG code are unmaintainable. Changing the
  prompt format for an A/B test means touching every call site.
- A template library centralizes prompt logic, enables versioning, and makes
  A/B testing one-line: switch template by name.
- Jinja2 is the right tool: it's used by every major Python web framework, supports
  conditionals/loops in templates, and has a clean render API.

TEMPLATE TAXONOMY:
  1. BASIC RAG — minimal context-stuffing prompt (baseline)
  2. CHAIN-OF-THOUGHT — instructs the model to reason step-by-step before answering.
     CoT improves accuracy on multi-hop questions and complex reasoning. It costs
     more tokens but reduces hallucination on hard queries.
  3. FEW-SHOT — provides example (query, reasoning, answer) triples before the real query.
     Few-shot works best for format consistency (e.g., always answer with bullet points,
     always cite sources). 2-3 examples typically capture the pattern; more examples
     add cost with diminishing returns.
  4. STRUCTURED OUTPUT — instructs the model to produce JSON. Useful when downstream
     code needs to parse the answer programmatically.
  5. ADVERSARIAL/SAFETY — adds explicit instructions to refuse out-of-scope questions
     and to not hallucinate. Important for production RAG systems.

COT DESIGN DECISION:
  I use "scratchpad" CoT (explicit <thinking> tags) rather than just "think step by step."
  Explicit tags make it easier to parse/log the reasoning trace separately from the answer.
  They also signal to the model that the thinking block is not part of the final answer,
  reducing rambling in the answer itself.
"""

from jinja2 import Environment, BaseLoader, TemplateNotFound
from typing import Dict, Any, List, Optional
import json


# ──────────────────────────────────────────────
# Template definitions
# ──────────────────────────────────────────────

TEMPLATES: Dict[str, str] = {

    # ── 1. Basic RAG ──────────────────────────────────────────────────────────
    "basic_rag": """\
You are a helpful research assistant. Answer the user's question using ONLY the information in the provided sources. If the sources do not contain enough information, say "I don't have enough information to answer this."

SOURCES:
{{ context }}

QUESTION: {{ query }}

ANSWER:""",

    # ── 2. Chain-of-Thought ───────────────────────────────────────────────────
    "chain_of_thought": """\
You are a careful research assistant. You will answer the user's question using ONLY the provided sources.

Follow this process:
1. In a <thinking> block, identify the key claims in each source relevant to the question.
2. Note any contradictions or gaps between sources.
3. Synthesize the evidence into a coherent answer.
4. In your <answer> block, write a concise, well-cited response.

SOURCES:
{% for chunk in chunks %}
[Source {{ loop.index }}: {{ chunk.domain }}/{{ chunk.subdomain }}, {{ chunk.year }}, {{ chunk.citation_count }} citations]
{{ chunk.content }}
{% endfor %}

QUESTION: {{ query }}

<thinking>
Step 1 — Relevant evidence per source:
{% for chunk in chunks %}
- Source {{ loop.index }}: [Identify what this source says about the question]
{% endfor %}

Step 2 — Contradictions or gaps: [Note any]

Step 3 — Synthesis: [Draw conclusion from the evidence]
</thinking>

<answer>
""",

    # ── 3. Few-Shot ───────────────────────────────────────────────────────────
    "few_shot": """\
You are a research assistant that answers questions from scientific literature. Here are examples of the expected format:

{% for example in examples %}
---
EXAMPLE {{ loop.index }}:
Sources: {{ example.sources_summary }}
Question: {{ example.question }}
Answer: {{ example.answer }}
---
{% endfor %}

Now answer the following question using the same format.

SOURCES:
{{ context }}

QUESTION: {{ query }}

ANSWER:""",

    # ── 4. Structured Output (JSON) ───────────────────────────────────────────
    "structured_output": """\
You are a research assistant. Answer the question using ONLY the provided sources. Return your answer as a JSON object with exactly this schema:

{
  "answer": "string — your direct answer to the question",
  "confidence": "high | medium | low — based on how well the sources support the answer",
  "sources_used": [list of source indices (1-based) that you cited],
  "reasoning": "string — brief explanation of how you derived the answer",
  "caveats": "string — any limitations or missing information (null if none)"
}

SOURCES:
{% for chunk in chunks %}
[{{ loop.index }}] {{ chunk.domain }}/{{ chunk.subdomain }} ({{ chunk.year }}): {{ chunk.content }}
{% endfor %}

QUESTION: {{ query }}

Respond ONLY with valid JSON, no markdown fences, no additional text.

JSON:""",

    # ── 5. Adversarial / Safety ───────────────────────────────────────────────
    "safety_rag": """\
You are a research assistant with strict grounding requirements.

RULES:
1. Answer ONLY from the provided sources. Do not use any prior knowledge.
2. If a claim is not supported by the sources, do not make it.
3. If the question is unrelated to the sources, respond: "This question is outside the scope of the provided documents."
4. If the sources contradict each other, acknowledge the contradiction.
5. Never speculate, extrapolate, or hallucinate facts.

SOURCES:
{{ context }}

QUESTION: {{ query }}

GROUNDED ANSWER (cite source numbers inline, e.g. [1]):""",

    # ── 6. Multi-hop reasoning ────────────────────────────────────────────────
    "multi_hop": """\
You are a research assistant handling a complex question that may require connecting information across multiple sources.

SOURCES:
{% for chunk in chunks %}
[Source {{ loop.index }}] {{ chunk.title }} ({{ chunk.year }}):
{{ chunk.content }}
{% endfor %}

QUESTION: {{ query }}

To answer this question, follow these steps:
1. DECOMPOSE: Break the question into sub-questions.
2. LOCATE: For each sub-question, identify which source(s) contain relevant information.
3. CONNECT: Explain how the pieces fit together to form a complete answer.
4. ANSWER: Provide a final, concise answer.

STEP 1 — Sub-questions:
""",
}

# ──────────────────────────────────────────────
# Few-shot example bank
# ──────────────────────────────────────────────

FEW_SHOT_EXAMPLES: List[Dict[str, str]] = [
    {
        "sources_summary": "Two ML papers: one on transformer attention (2017), one on BERT fine-tuning (2019)",
        "question": "How did transformers improve NLP compared to previous architectures?",
        "answer": (
            "Transformers replaced recurrent architectures (RNNs/LSTMs) with self-attention, "
            "enabling parallel processing of sequences rather than sequential computation. "
            "This made training significantly faster and allowed models to capture long-range "
            "dependencies more effectively. BERT then showed that pre-training on large corpora "
            "followed by fine-tuning outperformed task-specific architectures on most NLP benchmarks."
        ),
    },
    {
        "sources_summary": "A biology paper on CRISPR (2020) and a clinical trial review (2022)",
        "question": "What are the current limitations of CRISPR for therapeutic use?",
        "answer": (
            "Current CRISPR limitations for therapy include: (1) off-target editing, where the "
            "Cas9 enzyme cuts unintended genomic sites; (2) delivery challenges, as the editing "
            "machinery must reach target cells efficiently; and (3) immune responses, since the "
            "bacterial-derived Cas9 protein can trigger immune reactions in human patients. "
            "The 2022 clinical review noted that most current trials focus on ex vivo editing "
            "(cells modified outside the body) to avoid the in vivo delivery problem."
        ),
    },
    {
        "sources_summary": "An economics paper on network effects (2018) and a platform regulation study (2023)",
        "question": "Why do digital platforms tend toward monopoly?",
        "answer": (
            "Digital platforms exhibit strong network effects: the platform becomes more valuable "
            "to each user as more users join (e.g., a social network with more connections). "
            "Combined with near-zero marginal costs for adding users and data-driven feedback loops "
            "that improve the product, these dynamics create winner-take-most markets. "
            "The 2023 regulation study noted that switching costs and data lock-in reinforce "
            "dominance, making organic competition difficult without structural intervention."
        ),
    },
]


# ──────────────────────────────────────────────
# Template engine
# ──────────────────────────────────────────────

class DictLoader(BaseLoader):
    """Jinja2 loader that reads templates from a Python dict."""

    def __init__(self, templates: Dict[str, str]):
        self._templates = templates

    def get_source(self, environment, template):
        if template not in self._templates:
            raise TemplateNotFound(template)
        source = self._templates[template]
        return source, template, lambda: True


class PromptLibrary:
    """
    Central registry for all RAG prompt templates.

    INTERVIEW NOTE:
    Jinja2 autoescaping is OFF here (autoescape=False) because we're generating
    text prompts, not HTML. Autoescaping would escape angle brackets in <thinking>
    tags, breaking the template.
    """

    def __init__(self, templates: Dict[str, str] = TEMPLATES):
        self.env = Environment(
            loader=DictLoader(templates),
            autoescape=False,
            trim_blocks=True,
            lstrip_blocks=True,
        )
        self._templates = templates

    def list_templates(self) -> List[str]:
        return list(self._templates.keys())

    def render(self, template_name: str, **kwargs) -> str:
        """
        Render a named template with the provided variables.

        INTERVIEW NOTE on **kwargs design:
        Each template expects different variables (some need `chunks` as a list,
        others need `context` as a pre-formatted string). The caller is responsible
        for passing the right variables. An alternative would be a typed TemplateInput
        dataclass per template, but that's over-engineering for a template library.
        """
        tmpl = self.env.get_template(template_name)
        return tmpl.render(**kwargs)

    def render_basic_rag(self, query: str, context: str) -> str:
        return self.render("basic_rag", query=query, context=context)

    def render_cot(self, query: str, chunks: List[Dict]) -> str:
        return self.render("chain_of_thought", query=query, chunks=chunks)

    def render_few_shot(
        self,
        query: str,
        context: str,
        examples: Optional[List[Dict]] = None,
    ) -> str:
        return self.render(
            "few_shot",
            query=query,
            context=context,
            examples=examples or FEW_SHOT_EXAMPLES,
        )

    def render_structured(self, query: str, chunks: List[Dict]) -> str:
        return self.render("structured_output", query=query, chunks=chunks)

    def render_safety(self, query: str, context: str) -> str:
        return self.render("safety_rag", query=query, context=context)

    def render_multi_hop(self, query: str, chunks: List[Dict]) -> str:
        return self.render("multi_hop", query=query, chunks=chunks)

    def compare_templates(self, query: str, chunks: List[Dict]) -> Dict[str, str]:
        """Render the same query through all templates for side-by-side comparison."""
        context = "\n\n".join(
            f"[Source {i+1}] {c.get('content', '')}"
            for i, c in enumerate(chunks)
        )
        return {
            "basic_rag":        self.render_basic_rag(query, context),
            "chain_of_thought": self.render_cot(query, chunks),
            "few_shot":         self.render_few_shot(query, context),
            "structured_output": self.render_structured(query, chunks),
            "safety_rag":       self.render_safety(query, context),
            "multi_hop":        self.render_multi_hop(query, chunks),
        }


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("TASK 8: PROMPT TEMPLATE LIBRARY")
    print("=" * 60)

    library = PromptLibrary()
    print(f"\nAvailable templates: {library.list_templates()}")

    # Mock chunks for demo (in production, comes from Task 7's context assembly)
    mock_chunks = [
        {
            "domain": "technology",
            "subdomain": "machine_learning",
            "year": 2023,
            "citation_count": 142,
            "title": "Scaling Laws for Neural Language Models",
            "content": (
                "Attention mechanisms allow transformer models to weigh the importance of "
                "different positions in the input sequence dynamically. Unlike recurrent "
                "networks, attention processes all positions in parallel, enabling efficient "
                "training on modern hardware."
            ),
        },
        {
            "domain": "technology",
            "subdomain": "machine_learning",
            "year": 2021,
            "citation_count": 89,
            "title": "Efficient Transformers: A Survey",
            "content": (
                "The quadratic complexity of self-attention with respect to sequence length "
                "is the primary computational bottleneck of transformer models. Efficient "
                "variants such as Longformer and BigBird use sparse attention patterns to "
                "reduce this to linear or near-linear complexity."
            ),
        },
        {
            "domain": "technology",
            "subdomain": "systems",
            "year": 2022,
            "citation_count": 34,
            "title": "Flash Attention: Fast Memory-Efficient Exact Attention",
            "content": (
                "FlashAttention reorders the attention computation to exploit GPU memory "
                "hierarchy, reducing memory reads and writes by fusing operations. It produces "
                "exact attention outputs (not approximate) while being 2-4x faster than "
                "standard implementations."
            ),
        },
    ]

    query = "How does attention work in transformers and what are the efficiency trade-offs?"

    print(f"\nQuery: {query}\n")

    # Demo each template
    for name in library.list_templates():
        print(f"\n{'='*60}")
        print(f"TEMPLATE: {name.upper()}")
        print(f"{'='*60}")

        if name in ("basic_rag", "safety_rag", "few_shot"):
            context = "\n\n".join(
                f"[Source {i+1}] ({c['year']}, {c['citation_count']} citations): {c['content']}"
                for i, c in enumerate(mock_chunks)
            )
            if name == "few_shot":
                prompt = library.render_few_shot(query, context)
            elif name == "safety_rag":
                prompt = library.render_safety(query, context)
            else:
                prompt = library.render_basic_rag(query, context)
        elif name == "chain_of_thought":
            prompt = library.render_cot(query, mock_chunks)
        elif name == "structured_output":
            prompt = library.render_structured(query, mock_chunks)
        elif name == "multi_hop":
            prompt = library.render_multi_hop(query, mock_chunks)
        else:
            continue

        print(prompt[:600] + ("..." if len(prompt) > 600 else ""))

    # Save template source to JSON for inspection
    with open("task8_templates.json", "w") as f:
        json.dump(
            {name: tmpl for name, tmpl in TEMPLATES.items()},
            f, indent=2
        )
    print("\n\nTemplate sources saved to task8_templates.json")
