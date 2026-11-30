"""Qdrant: stores chunk vectors and finds the ones closest to a question."""

from functools import lru_cache

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from rag_production_agent.config import get_settings, secret
from rag_production_agent.models import SearchResult


class VectorStore:
    def __init__(self, url: str, collection: str, dim: int, api_key: str | None = None):
        if url == ":memory:":
            self.client = QdrantClient(location=":memory:")
        else:
            self.client = QdrantClient(url=url, api_key=api_key, timeout=30)
        self.collection = collection
        self.dim = dim
        self._create_collection_if_missing()

    def _create_collection_if_missing(self) -> None:
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE),
            )
            return

        # Fail fast if the embedding model changed but the old collection is still there.
        existing_dim = self.client.get_collection(self.collection).config.params.vectors.size
        if existing_dim != self.dim:
            raise ValueError(
                f"Collection '{self.collection}' stores {existing_dim}-dim vectors, but the embedder makes "
                f"{self.dim}-dim ones. Use a new QDRANT_COLLECTION (or delete the old one) and re-ingest."
            )

    def upsert(self, ids: list[str], vectors: list[list[float]], payloads: list[dict]) -> None:
        points = [PointStruct(id=i, vector=v, payload=p) for i, v, p in zip(ids, vectors, payloads, strict=True)]
        self.client.upsert(self.collection, points=points)

    def search(self, vector: list[float], top_k: int = 5) -> list[SearchResult]:
        hits = self.client.query_points(self.collection, query=vector, limit=top_k, with_payload=True).points
        return [
            SearchResult(text=hit.payload["text"], source=hit.payload.get("source", ""), score=hit.score)
            for hit in hits
            if hit.payload and hit.payload.get("text")
        ]

    def is_reachable(self) -> bool:
        try:
            self.client.get_collections()
            return True
        except Exception:
            return False


@lru_cache
def get_store() -> VectorStore:
    s = get_settings()
    return VectorStore(s.qdrant_url, s.qdrant_collection, s.embed_dim, secret(s.qdrant_api_key))
