# AuroraStay Hotels Policy Assistant

AuroraStay is a retrieval-augmented generation (RAG) application for answering
hotel-policy questions from an approved policy knowledge base. The repository
contains the deployable Flask API, Streamlit interface, and serialized 329-vector
FAISS index produced by the evaluated project notebook.

## Architecture

- `backend/` loads the FAISS index, performs hybrid semantic/lexical retrieval,
  and generates answers constrained to the retrieved policy evidence.
- `frontend/` provides the staff-facing Streamlit interface.
- `docker-compose.yml` builds and connects both services.
- `.env.example` documents the required environment variables without storing
  any credential.

## Configuration

Copy `.env.example` to `.env` and replace the placeholder locally:

```text
OPENAI_API_KEY=replace_with_your_openai_api_key
OPENAI_API_BASE=https://api.openai.com/v1
```

`.env` is ignored by Git. Never commit API keys or other credentials. In GitHub
Codespaces, add the same names as Codespaces secrets instead of creating `.env`.

## Run with Docker Compose

```bash
docker compose up --build
```

The services are then available at:

- Flask API: `http://localhost:7860`
- Streamlit UI: `http://localhost:8501`

Useful API routes are:

- `GET /health`
- `POST /v1/relevant_chunks`
- `POST /v1/answer`
- `POST /v1/answer_with_relevant_chunks`

Example request:

```bash
curl -X POST http://localhost:7860/v1/answer_with_relevant_chunks \
  -H "Content-Type: application/json" \
  -d '{"query":"What is the pet fee at ASH-MIA Brickell?","k":4}'
```

For GitHub Codespaces deployment, make forwarded ports `7860` and `8501`
public before using their URLs outside the Codespace.

