"""Data shapes passed between the pipeline, the API and the Inngest workflows."""

from pydantic import BaseModel


class Document(BaseModel):
    """A PDF split into chunks. `source` is the name chunks are stored under."""

    source: str
    chunks: list[str]


class SearchResult(BaseModel):
    text: str
    source: str
    score: float


class Answer(BaseModel):
    answer: str
    sources: list[str]
    num_contexts: int
