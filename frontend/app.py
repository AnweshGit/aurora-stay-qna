"""Streamlit user interface for AuroraStay's policy assistant."""

from __future__ import annotations

import os

import requests
import streamlit as st


BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:7860").rstrip("/")

st.set_page_config(page_title="AuroraStay Policy Assistant", page_icon="🏨", layout="wide")

with st.sidebar:
    st.header("⚙️ Parameters")
    k = st.slider(
        "Chunks to retrieve",
        min_value=1,
        max_value=10,
        value=4,
        help="Higher values improve coverage but can add irrelevant context.",
    )
    temperature = st.slider(
        "Temperature", min_value=0.0, max_value=1.0, value=0.0, step=0.1
    )
    top_p = st.slider(
        "Top-p", min_value=0.1, max_value=1.0, value=1.0, step=0.1
    )
    max_tokens = st.slider(
        "Maximum answer tokens", min_value=64, max_value=1024, value=512, step=64
    )

st.title("🏨 AuroraStay Policy Assistant")
st.caption("Answers are grounded in the supplied AuroraStay policy documents.")

response_type = st.radio(
    "Response mode", ["Answer + sources", "Answer only"], horizontal=True
)
query = st.text_area(
    "Staff question",
    placeholder=(
        "Example: I have a service dog at ASH-BOS Harbor. "
        "Do I pay the pet fee, and what may the front desk ask?"
    ),
)

if st.button("Get policy answer", type="primary"):
    if not query.strip():
        st.warning("Enter a hotel-policy question.")
    else:
        endpoint = (
            "/v1/answer_with_relevant_chunks"
            if response_type == "Answer + sources"
            else "/v1/answer"
        )
        payload = {
            "query": query,
            "k": k,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
        }

        try:
            with st.spinner("Retrieving policy evidence and drafting an answer…"):
                response = requests.post(
                    f"{BACKEND_URL}{endpoint}", json=payload, timeout=120
                )
            response.raise_for_status()
            result = response.json()

            st.subheader("Answer")
            st.write(result["answer"])

            if response_type == "Answer + sources":
                st.subheader("Supporting policy excerpts")
                for index, chunk in enumerate(result["relevant_chunks"], start=1):
                    with st.expander(f"Retrieved chunk {index}"):
                        st.code(chunk, language=None)
        except requests.exceptions.HTTPError:
            try:
                message = response.json().get("error", response.text)
            except ValueError:
                message = response.text
            st.error(f"The API rejected the request: {message}")
        except requests.exceptions.RequestException as error:
            st.error(f"Unable to connect to the AuroraStay API: {error}")

