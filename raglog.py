#!/usr/bin/env python3
"""
Concepts - RAG (Retrieval-Augmented Generation)
    1. Retrieval: Ingest and index a large corpus of documents (e.g. web server logs) using vector embeddings.
    2. Augmentation: At query time, retrieve the most relevant chunks based on semantic similarity to the user's question.
    3. Generation: Use a language model to generate an answer based on the retrieved context, providing a more informed and accurate response.

 Steps to populate RAG store:
    1. Parse log lines into structured data (IP, timestamp, method, path, status
    2. Chunk logs into overlapping segments (e.g. 10 lines with 20% overlap). There is a bit of experimentation to find the right chunk size 
        and overlap for your data and use case. Too small chunks may lose context, while too large chunks may dilute relevance. Overlap helps capture patterns that span chunk boundaries.
    3. Embed each chunk using OpenAI embeddings and store in ChromaDB with metadata. Embeddings are the multi-dimensional vector 
        representations of the chunk's content, capturing semantic meaning for similarity search.

Not to scale...
[DOC_START]------------------------------------------------------------[DOC_END]
<----------------------- 1000 Total Characters ------------------------>

1. CHUNK A (0-400)      [========================================] 

                                       |Overlap|
2. CHUNK B (300-700)           [========================================] 

                                              |Overlap|
3. CHUNK C (600-1000)                  [========================================] 

Steps to query RAG store:
    1. Embed the user's question using the same embedding model to get a query vector.
    2. Search the ChromaDB collection for the top K most similar chunks. Uses cosine similarity, which is a fancy way of measuring how close two vectors are in the multi-dimensional 
        space. The closer the vectors, the more semantically similar the chunk is to the question.
    3. Pass the retrieved chunks as context to a language model (e.g. GPT-4o-mini) along with the user's question. The system prompt instructs the model to analyze the log excerpts 
        and answer the question based on that information.

"""

import os
import re

import chromadb
from openai import OpenAI

from config import OPENAI_API_KEY, OPENAI_BASE_URL

# ── Workflow flags ────────────────────────────────────────────────────────────
RUN_INGEST = True
RUN_QUERY = True

# ── Shared defaults ───────────────────────────────────────────────────────────
DB_DIR = "./chroma_db"
COLLECTION = "access_logs"
EMBED_MODEL = "text-embedding-3-small"

# ── Ingest defaults ───────────────────────────────────────────────────────────
LOG_FILE = "access.log"
CHUNK_SIZE = 10
OVERLAP_PCT = 0.20
BATCH_SIZE = 10
DEFAULT_LIMIT = 1000      # 0 = ingest all lines
RESET_COLLECTION = True

# ── Query defaults ────────────────────────────────────────────────────────────
CHAT_MODEL = "gpt-4o-mini"
TOP_K = 5
QUESTION = "Which IPs had the most 404 errors?"
SYSTEM_PROMPT = (
    "You are a web server log analysis assistant. "
    "Answer the user's question based only on the provided log excerpts. "
    "Identify patterns, IP addresses, URLs, HTTP status codes, user agents, "
    "and anomalies as relevant. Be concise, specific, and cite line ranges "
    "or timestamps when useful."
)

LOG_RE = re.compile(
    r'(\S+) - - \[(.*?)\] "(.*?)" (\d+) (\d+|-) "(.*?)" "(.*?)" "-"'
)


def get_openai_client() -> OpenAI:
    if not OPENAI_API_KEY.strip():
        print("Set OPENAI_API_KEY in config.py before running.")
        raise SystemExit(1)

    kwargs = {"api_key": OPENAI_API_KEY}
    if OPENAI_BASE_URL.strip():
        kwargs["base_url"] = OPENAI_BASE_URL
    return OpenAI(**kwargs)


def parse_log_line(line: str) -> dict:
    line = line.rstrip("\n")
    m = LOG_RE.match(line)
    if m:
        ip, ts, request, status, size, _referer, _ua = m.groups()
        try:
            method, path, _proto = request.split(" ", 2)
        except ValueError:
            method, path = request, ""
        return {
            "raw": line,
            "ip": ip,
            "timestamp": ts,
            "method": method,
            "path": path,
            "status": int(status),
        }
    return {"raw": line, "ip": "", "timestamp": "", "method": "", "path": "", "status": 0}


def stream_chunks(filepath: str, chunk_size: int, overlap_pct: float, limit: int):
    overlap = max(1, round(chunk_size * overlap_pct))
    step = max(1, chunk_size - overlap)

    buf: list[tuple[int, dict]] = []
    idx = 0

    with open(filepath, "r", errors="replace") as fh:
        for raw in fh:
            if limit and idx >= limit:
                break
            buf.append((idx, parse_log_line(raw)))
            idx += 1

            if len(buf) == chunk_size:
                start = buf[0][0]
                yield start, [p for _, p in buf]
                buf = buf[step:]

    if buf:
        yield buf[0][0], [p for _, p in buf]


def embed_texts(client: OpenAI, texts: list[str]) -> list[list[float]]:
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [r.embedding for r in resp.data]


def flush_batch(oai: OpenAI, collection, ids: list, docs: list, metas: list) -> None:
    embeddings = embed_texts(oai, docs)
    collection.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=embeddings)


def create_rag_store(oai: OpenAI) -> None:
    chroma = chromadb.PersistentClient(path=DB_DIR)
    if RESET_COLLECTION:
        try:
            chroma.delete_collection(COLLECTION)
            print(f"Dropped existing collection '{COLLECTION}'.")
        except Exception:
            pass

    col = chroma.get_or_create_collection(
        name=COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )
    print(f"Collection '{COLLECTION}' has {col.count():,} existing chunks.")

    overlap = max(1, round(CHUNK_SIZE * OVERLAP_PCT))
    step = max(1, CHUNK_SIZE - overlap)
    effective_limit = DEFAULT_LIMIT if DEFAULT_LIMIT > 0 else None

    print(f"\nCounting lines in {LOG_FILE} …")
    with open(LOG_FILE, "r", errors="replace") as fh:
        total_lines = sum(1 for _ in fh)
    if effective_limit:
        total_lines = min(total_lines, effective_limit)

    total_chunks = max(0, (total_lines - CHUNK_SIZE) // step + 1)
    print(
        f"  {total_lines:,} lines  →  chunk_size={CHUNK_SIZE}  "
        f"overlap={overlap}  step={step}  ~{total_chunks:,} chunks expected"
    )

    print("\nIngesting …")
    ids: list[str] = []
    docs: list[str] = []
    metas: list[dict] = []
    total_flushed = 0

    chunk_gen = stream_chunks(LOG_FILE, CHUNK_SIZE, OVERLAP_PCT, DEFAULT_LIMIT)
    for start_line, chunk in chunk_gen:
        doc_text = "\n".join(p["raw"] for p in chunk)
        paths = [p["path"] for p in chunk if p.get("path")]
        unique_urls = list(dict.fromkeys(paths))

        ids.append(f"chunk_{start_line}")
        docs.append(doc_text)
        metas.append(
            {
                "start_line": start_line,
                "end_line": start_line + len(chunk) - 1,
                "urls": ",".join(unique_urls[:50]),
                "first_ts": chunk[0].get("timestamp", ""),
                "last_ts": chunk[-1].get("timestamp", ""),
            }
        )

        if len(ids) >= BATCH_SIZE:
            flush_batch(oai, col, ids, docs, metas)
            total_flushed += len(ids)
            ids, docs, metas = [], [], []

    if ids:
        flush_batch(oai, col, ids, docs, metas)
        total_flushed += len(ids)

    print(f"\nIngested {total_flushed:,} chunks.")
    print(f"Collection '{COLLECTION}' now contains {col.count():,} total chunks.")
    print(f"Database stored at: {os.path.abspath(DB_DIR)}")


def query_rag_store(oai: OpenAI) -> None:
    if not QUESTION.strip():
        print("Set QUESTION at the top of raglog.py before running query.")
        raise SystemExit(1)

    chroma = chromadb.PersistentClient(path=DB_DIR)
    try:
        col = chroma.get_collection(COLLECTION)
    except Exception:
        print(
            f"Collection '{COLLECTION}' not found in '{DB_DIR}'.\n"
            "Run ingest first to populate the database."
        )
        raise SystemExit(1)

    print(f"\nSearching {col.count():,} chunks for: \"{QUESTION}\"")
    q_resp = oai.embeddings.create(model=EMBED_MODEL, input=[QUESTION])
    q_vec = q_resp.data[0].embedding

    results = col.query(
        query_embeddings=[q_vec],
        n_results=min(TOP_K, col.count()),
        include=["documents", "metadatas", "distances"],
    )

    docs = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results["distances"][0]

    context_parts = []
    for i, (doc, meta, dist) in enumerate(zip(docs, metas, dists), start=1):
        similarity = 1 - dist
        header = (
            f"--- Chunk {i} "
            f"(lines {meta.get('start_line', '?')}-{meta.get('end_line', '?')}, "
            f"similarity={similarity:.3f}, "
            f"time: {meta.get('first_ts', '')} → {meta.get('last_ts', '')}) ---"
        )
        context_parts.append(f"{header}\n{doc}")
    context = "\n\n".join(context_parts)

    resp = oai.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Question: {QUESTION}\n\nRelevant log excerpts:\n{context}",
            },
        ],
    )
    answer = resp.choices[0].message.content

    print("\n" + "=" * 70)
    print("ANSWER")
    print("=" * 70)
    print(answer)
    print("\n" + "=" * 70)
    print(f"SOURCE CHUNKS  (top {len(docs)} of {col.count():,} total)")
    print("=" * 70)

    for i, (meta, dist) in enumerate(zip(metas, dists), start=1):
        urls_preview = meta.get("urls", "")
        if len(urls_preview) > 80:
            urls_preview = urls_preview[:77] + "..."
        print(
            f"  [{i}] lines {meta.get('start_line'):>7}-{meta.get('end_line'):<7}  "
            f"sim={1-dist:.3f}  "
            f"{meta.get('first_ts', '')} → {meta.get('last_ts', '')}"
        )
        if urls_preview:
            print(f"       urls: {urls_preview}")


def main() -> None:
    oai = get_openai_client()
    if RUN_INGEST:
        create_rag_store(oai)
    if RUN_QUERY:
        query_rag_store(oai)


if __name__ == "__main__":
    main()
