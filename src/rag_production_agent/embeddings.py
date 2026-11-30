"""Text → vectors, staying inside the embedding provider's per-minute quota.

Three layers of protection against the free-tier limit:
1. Texts are sent in small batches (batch_by_tokens).
2. A rate limiter waits before a batch would exceed the tokens/requests-per-minute budget.
3. If the provider still answers "429 / quota exceeded", the batch is retried with backoff.
"""

import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from functools import lru_cache

from tenacity import before_sleep_log, retry, retry_if_exception, stop_after_attempt, wait_random_exponential

from rag_production_agent.config import get_settings, secret

logger = logging.getLogger(__name__)


def estimate_tokens(text: str) -> int:
    # ~3 characters per token: deliberately pessimistic, so we stay under the real quota.
    return len(text) // 3 + 1


def batch_by_tokens(texts: list[str], max_tokens: int) -> list[list[str]]:
    """Group texts, in order, into batches of at most `max_tokens` (estimated).
    A text bigger than `max_tokens` gets a batch of its own."""
    batches: list[list[str]] = [[]]
    batch_tokens = 0
    for text in texts:
        tokens = estimate_tokens(text)
        if batches[-1] and batch_tokens + tokens > max_tokens:
            batches.append([])
            batch_tokens = 0
        batches[-1].append(text)
        batch_tokens += tokens
    return [b for b in batches if b]


class RateLimiter:
    """Allows at most `tpm` tokens and `rpm` requests in any 60-second window."""

    def __init__(self, tpm: int, rpm: int):
        self.tpm = tpm
        self.rpm = rpm
        self._sent: deque[tuple[float, int]] = deque()  # (time, tokens) of recent requests
        self._lock = threading.Lock()

    def wait_for(self, tokens: int) -> None:
        tokens = min(tokens, self.tpm)
        while True:
            with self._lock:
                now = time.monotonic()
                while self._sent and now - self._sent[0][0] >= 60:
                    self._sent.popleft()  # forget requests older than a minute

                used = sum(t for _, t in self._sent)
                if used + tokens <= self.tpm and len(self._sent) < self.rpm:
                    self._sent.append((now, tokens))
                    return
                wait = 60 - (now - self._sent[0][0])  # until the oldest request leaves the window

            logger.info("Embedding quota reached, waiting %.0fs", wait)
            time.sleep(wait)


def is_rate_limit_error(error: BaseException) -> bool:
    message = f"{type(error).__name__} {error}".lower()
    return any(s in message for s in ("429", "resourceexhausted", "resource_exhausted", "quota", "rate limit"))


class Embedder:
    """Wraps any `list[str] -> list[vector]` function with batching, rate limiting and retries."""

    def __init__(self, embed_batch: Callable[[list[str]], list[list[float]]], tpm: int, rpm: int):
        self._embed_batch = embed_batch
        self.limiter = RateLimiter(tpm, rpm)

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for batch in batch_by_tokens(texts, max_tokens=max(1, self.limiter.tpm // 4)):
            vectors.extend(self._embed_with_retry(batch))
        return vectors

    @retry(
        retry=retry_if_exception(is_rate_limit_error),
        wait=wait_random_exponential(multiplier=2, max=60),
        stop=stop_after_attempt(6),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    def _embed_with_retry(self, batch: list[str]) -> list[list[float]]:
        self.limiter.wait_for(sum(estimate_tokens(t) for t in batch))
        return self._embed_batch(batch)


@lru_cache  # one embedder per process, so every request shares the same rate limiter
def get_embedder() -> Embedder:
    s = get_settings()
    if s.embed_provider == "azure":
        from llama_index.embeddings.azure_openai import AzureOpenAIEmbedding

        client = AzureOpenAIEmbedding(
            model=s.azure_openai_embed_model,
            azure_deployment=s.azure_openai_embed_deployment,
            azure_endpoint=s.azure_openai_endpoint,
            api_key=secret(s.azure_openai_api_key),
            api_version=s.azure_openai_api_version,
        )
    else:
        from llama_index.embeddings.gemini import GeminiEmbedding

        client = GeminiEmbedding(model_name=s.gemini_embed_model, api_key=secret(s.gemini_api_key))

    return Embedder(client.get_text_embedding_batch, tpm=s.embed_tpm_limit, rpm=s.embed_rpm_limit)
