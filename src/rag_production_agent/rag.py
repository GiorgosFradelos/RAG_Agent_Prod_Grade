"""The RAG pipeline as plain functions.

The API, the Inngest workflows, the tests and the evaluation all call these.
The embedder, store and LLM default to the real ones from config, but can be
passed in, which is how tests swap in fakes.
"""

import uuid
from pathlib import Path

from rag_production_agent.config import get_settings
from rag_production_agent.embeddings import Embedder, get_embedder
from rag_production_agent.ingestion import load_and_chunk_pdf
from rag_production_agent.llm import LLM, get_llm
from rag_production_agent.models import Answer, Document, SearchResult
from rag_production_agent.vector_store import VectorStore, get_store

NO_CONTEXT_ANSWER = "I couldn't find anything relevant to that question in the uploaded documents."


# --- Ingestion --------------------------------------------------------------------


def chunk_pdf(path: str | Path, source: str | None = None) -> Document:
    s = get_settings()
    chunks = load_and_chunk_pdf(path, s.chunk_size, s.chunk_overlap)
    return Document(source=source or Path(path).name, chunks=chunks)


def point_ids(source: str, start: int, count: int) -> list[str]:
    """Same document + same position → same ID, so re-ingesting overwrites instead of duplicating."""
    return [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source}:{start + i}")) for i in range(count)]


def index_chunks(
    chunks: list[str],
    source: str,
    offset: int = 0,
    *,
    embedder: Embedder | None = None,
    store: VectorStore | None = None,
) -> int:
    """Embed chunks and store them. `offset` is the position of chunks[0] in the document."""
    if not chunks:
        return 0
    vectors = (embedder or get_embedder()).embed(chunks)
    payloads = [{"source": source, "text": text, "chunk_index": offset + i} for i, text in enumerate(chunks)]
    (store or get_store()).upsert(point_ids(source, offset, len(chunks)), vectors, payloads)
    return len(chunks)


def ingest_pdf(
    path: str | Path,
    source: str | None = None,
    *,
    embedder: Embedder | None = None,
    store: VectorStore | None = None,
) -> int:
    """Ingest a whole PDF in one go (scripts, eval, tests). The app uses the Inngest workflow instead."""
    doc = chunk_pdf(path, source)
    return index_chunks(doc.chunks, doc.source, embedder=embedder, store=store)


# --- Query ------------------------------------------------------------------------


def search(
    question: str,
    top_k: int | None = None,
    *,
    embedder: Embedder | None = None,
    store: VectorStore | None = None,
) -> list[SearchResult]:
    vector = (embedder or get_embedder()).embed([question])[0]
    return (store or get_store()).search(vector, top_k or get_settings().top_k)


def generate(question: str, results: list[SearchResult], *, llm: LLM | None = None) -> Answer:
    if results:
        text = (llm or get_llm()).generate(question, [r.text for r in results])
    else:
        text = NO_CONTEXT_ANSWER  # nothing retrieved: don't pay for an LLM call that can only guess
    return Answer(
        answer=text,
        sources=list(dict.fromkeys(r.source for r in results)),  # unique, best match first
        num_contexts=len(results),
    )


def answer(
    question: str,
    top_k: int | None = None,
    *,
    embedder: Embedder | None = None,
    store: VectorStore | None = None,
    llm: LLM | None = None,
) -> Answer:
    results = search(question, top_k, embedder=embedder, store=store)
    return generate(question, results, llm=llm)
