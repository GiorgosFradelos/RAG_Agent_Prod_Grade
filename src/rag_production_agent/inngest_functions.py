"""Inngest functions: durable, retried and observable versions of the pipeline steps.

Each `ctx.step.run(...)` is a checkpoint. If a later step fails, Inngest retries
only that step and reuses the saved results of the earlier ones.
"""

import logging

import inngest

from rag_production_agent import rag
from rag_production_agent.config import get_settings
from rag_production_agent.embeddings import batch_by_tokens
from rag_production_agent.models import Answer, Document, SearchResult

INGEST_EVENT = "rag/ingest_pdf"
QUERY_EVENT = "rag/query_pdf_ai"

inngest_client = inngest.Inngest(
    app_id=get_settings().inngest_app_id,
    is_production=not get_settings().inngest_dev,
    logger=logging.getLogger("uvicorn"),
    serializer=inngest.PydanticSerializer(),
)


@inngest_client.create_function(fn_id="RAG: Ingest PDF", trigger=inngest.TriggerEvent(event=INGEST_EVENT))
async def ingest_pdf(ctx: inngest.Context) -> dict:
    path = ctx.event.data["pdf_path"]
    source = ctx.event.data.get("source_id", path)

    doc = await ctx.step.run("load-and-chunk", lambda: rag.chunk_pdf(path, source), output_type=Document)

    # One step per batch, each about one minute of embedding quota.
    # Finished batches are saved; a failure only retries its own batch.
    offset = 0
    for i, batch in enumerate(batch_by_tokens(doc.chunks, get_settings().embed_tpm_limit)):
        await ctx.step.run(
            f"embed-and-upsert-{i}",
            lambda batch=batch, offset=offset: rag.index_chunks(batch, doc.source, offset),
            output_type=int,
        )
        offset += len(batch)

    return {"ingested": offset}


@inngest_client.create_function(fn_id="RAG: Query PDF", trigger=inngest.TriggerEvent(event=QUERY_EVENT))
async def query_pdf(ctx: inngest.Context) -> dict:
    question = ctx.event.data["question"]
    top_k = int(ctx.event.data.get("top_k", get_settings().top_k))

    results = await ctx.step.run("search", lambda: rag.search(question, top_k), output_type=list[SearchResult])
    answer = await ctx.step.run("generate", lambda: rag.generate(question, results), output_type=Answer)
    return answer.model_dump()


FUNCTIONS = [ingest_pdf, query_pdf]
