"""Flask API serving the AuroraStay RAG pipeline."""

from __future__ import annotations

import os
from pathlib import Path

from flask import Flask, jsonify, request
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from rag_utils import rag, retrieve


EMBED_MODEL = os.getenv("EMBED_MODEL", "HarishMaths/Hotel-Policy-Embedding")
VECTORSTORE_PATH = Path(__file__).resolve().parent / "faiss_index"

rag_api = Flask("AuroraStay API")

embeddings = HuggingFaceEmbeddings(
    model_name=EMBED_MODEL,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)
vectorstore = FAISS.load_local(
    str(VECTORSTORE_PATH), embeddings, allow_dangerous_deserialization=True
)


def request_parameters() -> dict:
    """Validate and normalize a JSON inference request."""
    data = request.get_json(silent=True) or {}
    query = str(data.get("query", "")).strip()
    if not query:
        raise ValueError("'query' must be a non-empty string.")

    k = int(data.get("k", 4))
    if not 1 <= k <= 10:
        raise ValueError("'k' must be between 1 and 10.")

    temperature = float(data.get("temperature", 0.0))
    top_p = float(data.get("top_p", 1.0))
    max_tokens = int(data.get("max_tokens", 512))
    if not 0.0 <= temperature <= 2.0:
        raise ValueError("'temperature' must be between 0 and 2.")
    if not 0.0 < top_p <= 1.0:
        raise ValueError("'top_p' must be greater than 0 and at most 1.")
    if not 64 <= max_tokens <= 2048:
        raise ValueError("'max_tokens' must be between 64 and 2048.")

    return {
        "query": query,
        "k": k,
        "model_name": str(data.get("model_name", "gpt-4o-mini")),
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
    }


@rag_api.errorhandler(ValueError)
def invalid_request(error):
    return jsonify({"error": str(error)}), 400


@rag_api.get("/")
def home():
    return jsonify(
        {
            "service": "AuroraStay RAG API",
            "status": "ready",
            "vectors": vectorstore.index.ntotal,
        }
    )


@rag_api.get("/health")
def health():
    return jsonify({"status": "healthy"})


@rag_api.post("/v1/relevant_chunks")
def relevant_chunks():
    params = request_parameters()
    chunks = retrieve(
        query=params["query"], k=params["k"], vectorstore=vectorstore
    )
    return jsonify(
        {
            "query": params["query"],
            "k": params["k"],
            "relevant_chunks": chunks,
        }
    )


@rag_api.post("/v1/answer_with_relevant_chunks")
def answer_with_relevant_chunks():
    params = request_parameters()
    answer_text, chunks = rag(vectorstore=vectorstore, **params)
    return jsonify({**params, "answer": answer_text, "relevant_chunks": chunks})


@rag_api.post("/v1/answer")
def answer():
    params = request_parameters()
    answer_text, _ = rag(vectorstore=vectorstore, **params)
    return jsonify({"answer": answer_text})


if __name__ == "__main__":
    rag_api.run(host="0.0.0.0", port=7860, debug=False)

