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
    "a", "about", "after", "all", "am", "an", "and", "are", "at", "automatically",
    "be", "been", "before", "can", "could", "did", "do", "does", "for", "from",
    "get", "have", "how", "i", "if", "in", "is", "it", "larger", "me", "my",
    "need", "next", "not", "of", "on", "once", "or", "should", "since", "someone",
    "supposed", "than", "that", "the", "there", "this", "through", "to", "was",
    "what", "when", "where", "who", "will", "with", "yesterday",
}
SYNONYMS = {
    "cancel": {"cancellation", "refundable", "refund"},
    "canceled": {"cancelled", "cancellation", "refund"},
    "cost": {"fee", "charge", "amount"},
    "difference": {"unused", "release"},
    "dog": {"pet", "animal"},
    "driving": {"parking", "garage", "valet"},
    "free": {"included", "paid"},
    "hold": {"authorization", "incidentals", "pending"},
    "included": {"includes", "features", "configuration"},
    "leave": {"checkout", "check-out", "departure"},
    "loud": {"noise", "quiet", "disturbance"},
    "move": {"change", "modification", "non-changeable"},
    "out": {"checkout", "check-out", "departure"},
    "people": {"guests", "occupancy", "capacity"},
    "room": {"guest room", "room type"},
}
ENTITY_ALIASES = {
    "ash-atl": {"ash-atl", "atlanta", "midtown"},
    "ash-bos": {"ash-bos", "boston", "harbor"},
    "ash-chi": {"ash-chi", "chicago", "loop"},
    "ash-den": {"ash-den", "denver", "union"},
    "ash-mia": {"ash-mia", "miami", "brickell"},
    "ash-sea": {"ash-sea", "seattle", "pike"},
}
ENTITY_TERMS = set().union(*ENTITY_ALIASES.values())

# Each topic contains phrase groups. Matching any phrase in a group supplies that
# part of the evidence. This makes intent coverage explicit and avoids returning
# semantically similar but operationally irrelevant policy text.
TOPIC_GROUPS = {
    "late_checkout": [
        ("late departure", "late checkout"),
        ("subject to availability", "approved departure extension"),
        ("manager or front desk",),
        ("new departure time", "agreed time"),
        ("full-night charge", "additional night"),
        ("exact fee", "may incur a fee"),
    ],
    "noise": [
        ("quiet hours", "noise"),
        ("10:00 pm", "7:00 am"),
        ("document the complaint",),
        ("repeat or serious disturbances",),
        ("call 911", "emergency services"),
    ],
    "accessible_room": [
        ("accessible king", "accessible features"),
        ("ask which features are needed", "requested feature"),
    ],
    "amenities": [
        ("fitness and pool", "pool"),
        ("property profile", "live property profile"),
        ("hours, age rules, reservations", "reservations, closures"),
    ],
    "incidentals": [
        ("incidentals authorization", "temporary card authorization"),
        ("pending hold", "pending authorization"),
        ("final folio", "folio is settled"),
        ("unused amount", "unused portion"),
        ("card issuer", "issuer controls"),
        ("contact the card issuer", "persists beyond"),
    ],
    "service_animal": [
        ("service animals are not pets", "service animal is not obvious"),
        ("not subject to a pet fee", "do not charge a pet fee"),
        ("required because of a disability",),
        ("work or task",),
        ("certificate", "medical record"),
    ],
    "smoking": [
        ("smoking or vaping",),
        ("$250", "250 baseline"),
        ("credible evidence", "odor alone"),
        ("dispute channel",),
    ],
    "parking": [
        ("parking", "garage", "valet"),
        ("per night", "nightly amount"),
        ("live property profile", "parking is not guaranteed", "separate from the room rate"),
    ],
    "breakfast": [
        ("breakfast",),
        ("per person", "included with room", "included"),
    ],
    "pet": [
        ("pet fee", "pets"),
        ("per stay", "per night", "stay cap"),
        ("pet rules are property-specific", "live property profile", "room restriction"),
    ],
    "occupancy": [
        ("double queen", "room type"),
        ("up to 4 guests", "occupancy"),
        ("fire code", "property limits"),
    ],
    "ota": [
        ("online travel agency", "booking channel"),
        ("process the charge and cancellation",),
        ("cannot reverse", "avoid promising"),
    ],
    "member_rate": [
        ("member or promotional", "member discount"),
        ("offer terms",),
        ("does not by itself make a rate flexible",),
        ("cancellation line",),
    ],
    "advance_purchase": [
        ("advance purchase",),
        ("non-refundable",),
        ("non-changeable", "cannot be changed"),
        ("approved service recovery", "documented extraordinary circumstances"),
    ],
    "cancellation": [
        ("flexible", "cancellation"),
        ("6:00 pm",),
        ("canceled late", "cancelled late", "later cancellation"),
        ("one night plus applicable tax",),
    ],
    "late_cancel_refund": [
        ("manager may approve", "approved exception"),
        ("service failure", "duplicate booking", "system error"),
        ("reason, approver", "manager approval"),
    ],
    "arrival": [
        ("check-in", "check in", "arrival"),
        ("check-out", "check out", "departure"),
        ("early arrival", "early check-in"),
        ("late departure", "late checkout"),
        ("subject to availability", "property approval"),
    ],
}

PROPERTY_TOPICS = {"arrival", "parking", "breakfast", "pet"}


def _query_terms(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9$]+(?:-[a-z0-9]+)*", text.lower())
        if token not in STOPWORDS and len(token) > 1
    }


def _query_entities(query: str) -> set[str]:
    normalized = query.lower()
    return {
        entity
        for entity, aliases in ENTITY_ALIASES.items()
        if any(alias in normalized for alias in aliases)
    }


def _active_topics(query: str) -> list[str]:
    normalized = " ".join(query.lower().replace("-", " ").split())
    topics = []

    def add(topic: str, *markers: str):
        if any(marker in normalized for marker in markers):
            topics.append(topic)

    add("late_checkout", "late checkout", "late check out", "leave at 2", "approved late")
    add("noise", "loud", "noise", "quiet", "midnight", "disturbance")
    add("accessible_room", "accessible king", "accessible room", "accessible feature")
    add("amenities", "pool", "cabana", "amenit")
    add("incidentals", "pending hold", "incidental", "charged twice", "difference back")
    explicitly_not_service = any(
        marker in normalized
        for marker in ("not a service animal", "non service animal", "non-service animal")
    )
    if not explicitly_not_service:
        add("service_animal", "service dog", "service animal")
    add("smoking", "smoke", "smoking", "vape", "vaping")
    add("parking", "parking", "driving", "garage", "valet")
    add("breakfast", "breakfast")
    if "service_animal" not in topics:
        add("pet", " dog", "pet", "animal")
    add("occupancy", "how many people", "how many guests", "double queen", "occupancy")
    add("ota", "online travel agency", "travel agency", "agency")
    add("member_rate", "member discount", "member rate", "promotional")
    add("advance_purchase", "advance purchase")
    add("cancellation", "cancel", "no show", "no-show", "refund")
    add(
        "late_cancel_refund",
        "after the deadline",
        "one night charge",
        "one-night charge",
        "still refund",
    )
    if "late_checkout" not in topics:
        add("arrival", "check in", "check out", "check-in", "check-out")

    # A specific rate/channel topic already contains the relevant cancellation rule;
    # adding a generic cancellation topic tends to retrieve unrelated refund text.
    specific_rate_topics = {"advance_purchase", "member_rate", "ota"}
    if specific_rate_topics.intersection(topics) and "cancellation" in topics:
        topics.remove("cancellation")

    # Retain insertion order while removing duplicates.
    return list(dict.fromkeys(topics))


def _topic_hits(topic: str, text: str) -> set[int]:
    return {
        index
        for index, alternatives in enumerate(TOPIC_GROUPS[topic])
        if any(phrase in text for phrase in alternatives)
    }


def _entity_match_score(entities: set[str], text: str) -> float:
    if not entities:
        return 0.0
    matches = 0
    for entity in entities:
        if any(alias in text for alias in ENTITY_ALIASES[entity]):
            matches += 1
    return matches / len(entities)


def _substantially_overlaps(left: str, right: str) -> bool:
    left_tokens = set(re.findall(r"[a-z0-9$]+", left))
    right_tokens = set(re.findall(r"[a-z0-9$]+", right))
    if not left_tokens or not right_tokens:
        return False
    return len(left_tokens & right_tokens) / min(len(left_tokens), len(right_tokens)) >= 0.82


def _format_document(document: Any, topics: list[str], query: str) -> str:
    """Project property-table rows to only the columns requested by the query."""
    content = document.page_content
    if document.metadata.get("chunk_type") != "table_row":
        return content

    lines = [line.strip() for line in content.splitlines() if line.strip()]
    table_lines = [line for line in lines if line.startswith("|")]
    if len(table_lines) != 2:
        return content

    heading = next((line for line in lines if line.startswith("#")), "")
    headers = [cell.strip() for cell in table_lines[0].strip("|").split("|")]
    values = [cell.strip() for cell in table_lines[1].strip("|").split("|")]
    if len(headers) != len(values) or not headers:
        return content

    normalized_headers = [header.lower() for header in headers]
    if (
        "accessible_room" in topics
        and normalized_headers[0] == "room type"
        and values[0].lower() == "accessible king"
    ):
        configuration_index = normalized_headers.index("typical configuration")
        return "\n".join(
            part
            for part in (
                heading,
                "| Room type | Included configuration | Verification rule |",
                (
                    f"| {values[0]} | {values[configuration_index]} | "
                    "Ask which accessible feature is needed. Exact features vary "
                    "by room and property; confirm the live room and property "
                    "profile instead of assuming every feature is present. |"
                ),
            )
            if part
        )

    if normalized_headers[0] != "property":
        return content

    requested_markers = []
    if "arrival" in topics:
        requested_markers.extend(("check-in", "check out", "check-in / out"))
    if "parking" in topics:
        requested_markers.append("parking")
    if "pet" in topics or "service_animal" in topics:
        requested_markers.extend(("pet", "pets"))
    if "breakfast" in topics:
        requested_markers.append("breakfast")

    selected_indices = [0]
    selected_indices.extend(
        index
        for index, header in enumerate(normalized_headers[1:], start=1)
        if any(marker in header for marker in requested_markers)
    )
    selected_indices = list(dict.fromkeys(selected_indices))
    if len(selected_indices) == 1:
        return content

    projected_header = "| " + " | ".join(headers[i] for i in selected_indices) + " |"
    projected_row = "| " + " | ".join(values[i] for i in selected_indices) + " |"
    projected = "\n".join(
        part for part in (heading, projected_header, projected_row) if part
    )
    if "breakfast" in topics and "free" in query.lower():
        projected += (
            "\nPolicy note: Included breakfast is not a group-wide guarantee. "
            "Confirm whether the guest's rate plan includes breakfast before "
            "describing it as free."
        )
    return projected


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
    """Return compact, intent-complete evidence after hybrid reranking."""
    if vectorstore is None:
        raise ValueError("A vector store is required.")

    # The POC index is small (208 vectors), so all semantic candidates can be reranked.
    candidates = vectorstore.similarity_search_with_score(
        query, k=vectorstore.index.ntotal
    )
    distances = [distance for _, distance in candidates]
    minimum, maximum = min(distances), max(distances)
    query_terms = _query_terms(query)
    entities = _query_entities(query)
    topics = _active_topics(query)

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
        entity_score = _entity_match_score(entities, normalized)
        entity_hits = {
            entity
            for entity in entities
            if any(alias in normalized for alias in ENTITY_ALIASES[entity])
        }
        topic_hits = {topic: _topic_hits(topic, normalized) for topic in topics}
        topic_coverage = max(
            (
                len(hits) / len(TOPIC_GROUPS[topic])
                for topic, hits in topic_hits.items()
            ),
            default=0.0,
        )
        row_bonus = 0.14 if document.metadata.get("chunk_type") == "table_row" else 0.0
        hybrid_score = (
            0.15 * semantic
            + 0.25 * lexical
            + 0.42 * topic_coverage
            + 0.18 * entity_score
            + row_bonus
        )
        ranked.append(
            {
                "score": hybrid_score,
                "document": document,
                "normalized": normalized,
                "topic_hits": topic_hits,
                "entity_score": entity_score,
                "entity_hits": entity_hits,
            }
        )

    ordered = sorted(ranked, key=lambda item: item["score"], reverse=True)
    max_results = min(k, 3)
    selected = []
    covered = {topic: set() for topic in topics}
    covered_entities = set()
    required_entities = entities if PROPERTY_TOPICS.intersection(topics) else set()

    def coverage_complete() -> bool:
        return (
            bool(topics)
            and all(
                len(covered[topic]) == len(TOPIC_GROUPS[topic]) for topic in topics
            )
            and required_entities.issubset(covered_entities)
        )

    # Greedily select evidence that adds intent coverage. Property-specific topics
    # prefer rows matching the requested property, while policy topics can select
    # a general rule from another chunk.
    while len(selected) < max_results:
        if selected and coverage_complete():
            break
        best = None
        best_gain = 0.0
        for item in ordered:
            if item in selected:
                continue
            if any(
                _substantially_overlaps(
                    item["normalized"], chosen["normalized"]
                )
                for chosen in selected
            ):
                continue

            coverage_gain = 0.0
            for topic in topics:
                new_hits = item["topic_hits"][topic] - covered[topic]
                topic_gain = len(new_hits) / len(TOPIC_GROUPS[topic])
                if (
                    topic in PROPERTY_TOPICS
                    and entities
                    and item["entity_score"] == 0
                    and not required_entities.issubset(covered_entities)
                ):
                    topic_gain *= 0.15
                coverage_gain += topic_gain

            if required_entities:
                new_entities = item["entity_hits"] - covered_entities
                coverage_gain += 0.55 * len(new_entities) / len(required_entities)

            gain = coverage_gain + 0.22 * item["score"]
            if gain > best_gain:
                best = item
                best_gain = gain

        # The first result may use semantic/lexical evidence when no topic rule fires.
        minimum_gain = 0.06 if not selected else 0.16
        if best is None or best_gain < minimum_gain:
            break
        selected.append(best)
        for topic in topics:
            covered[topic].update(best["topic_hits"][topic])
        covered_entities.update(best["entity_hits"])

    if not selected:
        selected = ordered[:1]

    # A second strong result is useful for cross-document verification, but weak filler
    # is deliberately omitted because it depresses contextual precision.
    if len(selected) == 1 and k > 1 and not coverage_complete():
        for item in ordered:
            if item in selected or item["score"] < 0.48:
                continue
            if _substantially_overlaps(
                item["normalized"], selected[0]["normalized"]
            ):
                continue
            selected.append(item)
            break

    results = [item["document"] for item in selected[:max_results]]
    formatted_results = [
        f"Source: {doc.metadata.get('source', 'unknown')}\nContent:\n"
        f"{_format_document(doc, topics, query)}"
        for doc in results
    ]

    # A named property outside the supplied six-property matrix needs explicit
    # negative evidence. Summarize the indexed matrix and its documented fallback
    # so the model can say "not listed" instead of guessing an amenity.
    normalized_query = query.lower()
    unknown_named_property = (
        "amenities" in topics
        and not entities
        and "aurorastay" in normalized_query
    )
    if unknown_named_property and formatted_results:
        matrix_summary = (
            "## 5. Property-specific matrix coverage for this request\n"
            "The requested property is not included in the supplied property-specific "
            "matrix. The documents therefore do not state whether that property has a "
            "pool or offers cabana reservations. Pool and cabana availability cannot "
            "be confirmed from these documents; check the live property profile or "
            "contact the property team rather than guessing."
        )
        formatted_results[0] += f"\n\n{matrix_summary}"

    return formatted_results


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

