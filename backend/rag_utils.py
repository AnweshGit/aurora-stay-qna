"""Retrieval and grounded generation helpers for the AuroraStay API."""

from __future__ import annotations

import os
import re
import time
from typing import Any

from langchain_openai import ChatOpenAI


GROUNDING_RULES = """
1. Use only facts explicitly supported by the retrieved AuroraStay policy excerpts.
2. Answer the user's question directly and include material conditions, limits, fees,
   deadlines, exceptions, and escalation steps found in the excerpts.
3. Do not add outside knowledge or guess property-specific details.
4. Keep the answer concise, clear, and operationally useful to hotel staff.
5. Cite supporting source document names in a final "Sources" line.
6. If the excerpts are insufficient, say: "The available policy documents do not
   contain enough information to answer this question." Then state the appropriate
   verification or escalation step if the excerpts provide one.
7. If excerpts conflict, describe the conflict and do not choose a rule without support.
""".strip()

STOPWORDS = {
    "a", "an", "and", "at", "can", "do", "does", "for", "i", "in", "is",
    "it", "my", "of", "on", "the", "to", "what", "will", "with",
}
SYNONYMS = {
    "cancel": {"cancellation", "refundable"},
    "cost": {"fee", "charge"},
    "dog": {"pet", "animal"},
    "driving": {"parking"},
    "free": {"included"},
    "hold": {"authorization", "incidentals"},
    "loud": {"noise", "quiet"},
    "move": {"change", "modification"},
    "out": {"checkout", "departure"},
    "people": {"guests", "occupancy"},
}
ENTITY_TERMS = {
    "ash-atl", "ash-bos", "ash-chi", "ash-den", "ash-mia", "ash-sea",
    "atlanta", "boston", "brickell", "chicago", "denver", "harbor", "loop",
    "miami", "midtown", "pike", "seattle", "union",
}


def _query_terms(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9$]+(?:-[a-z0-9]+)*", text.lower())
        if token not in STOPWORDS and len(token) > 1
    }


def _invoke_with_retry(model: ChatOpenAI, prompt: str, attempts: int = 4):
    """Retry short-lived endpoint/authentication failures without hiding final errors."""
    for attempt in range(1, attempts + 1):
        try:
            return model.invoke(prompt)
        except Exception as error:
            message = str(error).lower()
            transient = any(
                marker in message
                for marker in ("401", "429", "timeout", "temporarily", "connection")
            )
            if attempt == attempts or not transient:
                raise
            time.sleep(2 ** (attempt - 1))


def retrieve(query: str, k: int = 4, vectorstore: Any = None) -> list[str]:
    """Return top-k semantic candidates after a lightweight lexical rerank."""
    if vectorstore is None:
        raise ValueError("A vector store is required.")

    # The POC index is small (208 vectors), so all semantic candidates can be reranked.
    candidates = vectorstore.similarity_search_with_score(
        query, k=vectorstore.index.ntotal
    )
    distances = [distance for _, distance in candidates]
    minimum, maximum = min(distances), max(distances)
    query_terms = _query_terms(query)

    ranked = []
    seen_content = set()
    for document, distance in candidates:
        normalized = " ".join(document.page_content.lower().split())
        if normalized in seen_content:
            continue
        seen_content.add(normalized)

        semantic = 1.0 - (distance - minimum) / (maximum - minimum or 1.0)
        matched_weight = 0.0
        total_weight = 0.0
        for term in query_terms:
            weight = 8.0 if term in ENTITY_TERMS else (
                4.0 if any(character.isdigit() for character in term) else 1.0
            )
            total_weight += weight
            alternatives = {term, *SYNONYMS.get(term, set())}
            if any(item in normalized for item in alternatives):
                matched_weight += weight

        lexical = matched_weight / (total_weight or 1.0)
        hybrid_score = 0.35 * semantic + 0.65 * lexical
        ranked.append((hybrid_score, document))

    ordered = sorted(ranked, key=lambda item: item[0], reverse=True)
    qualified = [item for item in ordered if item[0] >= 0.45][:k]
    minimum_results = min(2, k)
    if len(qualified) < minimum_results:
        qualified = ordered[:minimum_results]
    results = [document for _, document in qualified]
    return [
        f"Source: {doc.metadata.get('source', 'unknown')}\nContent:\n{doc.page_content}"
        for doc in results
    ]


def generate(query: str, retrieved_chunks: list[str], model: ChatOpenAI):
    """Generate an answer constrained to the retrieved policy excerpts."""
    context = "\n\n---\n\n".join(retrieved_chunks)
    prompt = f"""
You are AuroraStay Hotels' internal policy assistant.

User question:
{query}

Retrieved policy excerpts:
{context}

Rules:
{GROUNDING_RULES}

Answer:
""".strip()
    return _invoke_with_retry(model, prompt)


def rag(
    query: str,
    k: int = 4,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore: Any = None,
) -> tuple[str, list[str]]:
    """Run retrieval followed by grounded answer generation."""
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1"),
    )
    chunks = retrieve(query=query, k=k, vectorstore=vectorstore)
    answer = generate(query=query, retrieved_chunks=chunks, model=model)
    return answer.content, chunks

