"""HTTP API used by the UI, plus the endpoint Inngest calls to run the workflows.

GET  /health   the process is up
GET  /ready    Qdrant is reachable
POST /ingest   upload a PDF; ingestion runs in the background via Inngest
POST /query    answer a question right away
"""

import hashlib
import logging
import re

import inngest
import inngest.fast_api
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from qdrant_client.http.exceptions import ResponseHandlingException

from rag_production_agent import __version__, rag
from rag_production_agent.config import get_settings
from rag_production_agent.inngest_functions import FUNCTIONS, INGEST_EVENT, inngest_client
from rag_production_agent.models import Answer
from rag_production_agent.vector_store import get_store

logging.basicConfig(level=logging.INFO)

app = FastAPI(title="RAG Production Agent", version=__version__)
inngest.fast_api.serve(app, inngest_client, FUNCTIONS)  # serves /api/inngest


@app.exception_handler(ResponseHandlingException)
async def qdrant_unreachable(_, error: ResponseHandlingException) -> JSONResponse:
    """A clear 503 instead of a bare 500 when Qdrant is down."""
    logging.error("Qdrant unreachable: %s", error)
    url = get_settings().qdrant_url
    return JSONResponse(status_code=503, content={"detail": f"Vector store unreachable at {url}. Is Qdrant running?"})


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.get("/ready")
def ready() -> dict:
    try:
        reachable = get_store().is_reachable()
    except ResponseHandlingException:
        reachable = False
    if not reachable:
        raise HTTPException(503, "vector store unreachable")
    return {"status": "ready"}


class IngestResponse(BaseModel):
    source: str
    event_id: str


@app.post("/ingest", status_code=202)
async def ingest(file: UploadFile) -> IngestResponse:
    filename = file.filename or ""
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(400, "only PDF files are supported")

    # Keep letters, digits, spaces, dots and dashes: blocks names like "../../etc/passwd"
    safe_name = re.sub(r"[^\w.\- ]", "_", filename)
    data = await file.read()

    upload_dir = get_settings().upload_dir
    upload_dir.mkdir(parents=True, exist_ok=True)
    path = upload_dir / safe_name
    path.write_bytes(data)

    # The event ID is a hash of the file: Inngest ignores the same file sent twice.
    event_ids = await inngest_client.send(
        inngest.Event(
            name=INGEST_EVENT,
            id=f"ingest-{hashlib.sha256(data).hexdigest()}",
            data={"pdf_path": str(path.resolve()), "source_id": safe_name},
        )
    )
    return IngestResponse(source=safe_name, event_id=event_ids[0])


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)


@app.post("/query")
def query(request: QueryRequest) -> Answer:
    return rag.answer(request.question.strip(), request.top_k)
