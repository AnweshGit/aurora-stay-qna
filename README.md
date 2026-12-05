# AuroraStay Hotels Policy Assistant

This project is the full-code PGP AI/ML final project submission. It builds and
evaluates a retrieval-augmented generation (RAG) system over four AuroraStay
policy documents, then packages the pipeline behind a Flask API and Streamlit UI.

## Submission deliverable

The Great Learning submission is the executed HTML export of
`AuroraStay_Final_Project.ipynb`. The notebook covers every rubric section:

1. document loading and structure review;
2. token-aware chunking, embeddings, hybrid FAISS/lexical retrieval, and grounded generation;
3. DeepEval faithfulness, contextual recall, contextual precision, and answer
   relevancy on evaluation and held-out test sets;
4. serialized vector database, Flask backend, dependencies, and Dockerfile;
5. Streamlit frontend, dependencies, and Dockerfile;
6. hosted inference examples with answers and retrieved evidence; and
7. business insights, confidence routing, and recommendations.

## Credentials

Copy `config.example.json` to `config.json` and enter an OpenAI-compatible API
key and base URL. A GitHub token may be added to the optional `GITHUB_TOKEN`
field for the notebook's repository-upload section. `config.json` is ignored by Git
and must never be committed.
The same values can instead be supplied as `OPENAI_API_KEY` and
`OPENAI_API_BASE` environment variables.

## Local notebook setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-notebook.txt
.\.venv\Scripts\python.exe -m ipykernel install --user --name aurorastay-rag
```

Run `AuroraStay_Final_Project.ipynb` from top to bottom with the
`aurorastay-rag` kernel, verify that every output is visible and error-free, and
export it to HTML.

## Container deployment

After the notebook creates `backend/faiss_index`, set the two environment
variables and run:

```powershell
docker compose up --build
```

The Flask API is exposed on port `7860`; the Streamlit UI is exposed on port
`8501`. In GitHub Codespaces, make both forwarded ports public before running
the notebook's hosted inference cells.

