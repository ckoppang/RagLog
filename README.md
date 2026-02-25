# RagLog (Demo Project)

RagLog is a **demo Retrieval-Augmented Generation (RAG)** project for analyzing web server access logs.

It ingests log chunks into a local ChromaDB vector store, retrieves relevant chunks for a question, and uses an OpenAI chat model to generate an answer grounded in those excerpts.

## What this demo does

- Parses access log lines
- Chunks logs with overlap
- Generates embeddings for each chunk
- Stores vectors and metadata in local `chroma_db/`
- Retrieves top matching chunks for a query
- Produces a concise answer from retrieved context

## Project files

- `raglog.py`: main script (ingest + query workflow)
- `config.py`: API configuration values
- `requirements.txt`: Python dependencies
- `access.log`: input log file (local data, not for GitHub)
- `chroma_db/`: local vector database files (generated, not for GitHub)

## Setup

1. Create and activate a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Setup the data file
   Download the zip file from https://www.kaggle.com/datasets/eliasdabbas/web-server-access-logs
   Unzip the file and nake sure the name of the file is "access.log".

## Configuration (required)

Before running, set these values in `config.py`:

- `OPENAI_API_KEY`: your OpenAI API key
- `OPENAI_BASE_URL`: API endpoint base URL (default is `https://api.openai.com/v1`)

Example:

```python
OPENAI_API_KEY = "your-api-key"
OPENAI_BASE_URL = "https://api.openai.com/v1"
```

## Run

```bash
python raglog.py
```

Behavior is controlled by flags and constants near the top of `raglog.py`, including:

- `RUN_INGEST`, `RUN_QUERY`
- `LOG_FILE`, `DB_DIR`, `COLLECTION`
- `EMBED_MODEL`, `CHAT_MODEL`
- `QUESTION`, `TOP_K`

## Notes

- This is a demo project for learning and experimentation, not a production-ready system.
- Keep secrets out of version control.
- `access.log`, `chroma_db/`, and local config/secrets are ignored via `.gitignore`.
