import pytest
from tenacity import wait_none

from rag_production_agent.embeddings import estimate_tokens, batch_by_tokens, is_rate_limit_error
from rag_production_agent.embeddings import Embedder


def test_estimate_tokens_counts_about_three_characters_per_token():
    assert estimate_tokens("a" * 300) == 101
    assert estimate_tokens("a" * 400) == 134


def test_batches_split_when_the_limit_is_reached():
    texts = ["a", "b", "c", "d", "e"]  # 1 token each
    batches = batch_by_tokens(texts, max_tokens=2)
    assert batches == [["a", "b"], ["c", "d"], ["e"]]


def test_no_texts_give_no_batches():
    assert batch_by_tokens([], max_tokens=2) == []


def test_a_text_bigger_than_the_limit_gets_its_own_batch():
    big = "x" * 300  # 300 // 3 + 1 = 101 tokens, far over the limit of 10
    batches = batch_by_tokens(["a", big, "b"], max_tokens=10)
    assert batches == [["a"], [big], ["b"]]


def test_a_text_exactly_at_the_limit_fits():
    exact = "x" * 27  # 27 // 3 + 1 = 10 tokens, exactly the limit
    assert batch_by_tokens([exact, "a"], max_tokens=10) == [[exact], ["a"]]


@pytest.mark.parametrize(
    "message",                       # the name of the argument…
    [                                 # …and the values it takes, one run each
        "429 Too Many Requests",
        "RESOURCE_EXHAUSTED: try later",
        "Quota exceeded for this project",
        "Rate limit reached",
    ],
)
def test_rate_limit_errors_are_recognised(message):
    assert is_rate_limit_error(Exception(message))


@pytest.mark.parametrize(
    "message",
    [
        "Invalid API key",
        "400 Bad Request: input is empty",
        "Connection refused",
        "Read timed out",
    ],
)
def test_other_errors_are_not_rate_limits(message):
    assert not is_rate_limit_error(Exception(message))


@pytest.fixture
def no_retry_wait(monkeypatch):
    """Retries happen immediately instead of after seconds of backoff."""
    monkeypatch.setattr(Embedder._embed_with_retry.retry, "wait", wait_none())


# Tests that a temporary rate-limit error gets retried and the work completes.
def test_embed_retries_rate_limit_errors(no_retry_wait):
    calls = []                                   # a list to record every call

    def flaky(texts):
        # print("Texts: ", texts)
        calls.append(texts)                             # record this call
        if len(calls) < 3:                              # 1st and 2nd call…
            raise RuntimeError("429 quota exceeded")    # …fail like Google would
        return [[1.0] for _ in texts]                   # 3rd call: one fake vector per text

    embedder = Embedder(flaky, tpm=10_000, rpm=100)
    vectors = embedder.embed(["a", "b"])

    assert vectors == [[1.0], [1.0]]             # the result eventually came back
    assert len(calls) == 3                       # it took exactly 3 attempts


def test_embed_does_not_retry_other_errors(no_retry_wait):
    calls = []

    def broken(texts):
        calls.append(texts)
        raise ValueError("invalid API key")

    embedder = Embedder(broken, tpm=10_000, rpm=100)

    with pytest.raises(ValueError):      # the error must come out…
        embedder.embed(["a"])

    assert len(calls) == 1             # …after how many attempts? You fill it in.



def test_embed_gives_up_after_six_attempts(no_retry_wait):
    calls = []

    def always_limited(texts):
        calls.append(texts)
        raise RuntimeError("429 quota exceeded")   # Google never recovers

    embedder = Embedder(always_limited, tpm=10_000, rpm=100)

    with pytest.raises(RuntimeError):              # after giving up, the 429 comes out
        embedder.embed(["a"])

    assert len(calls) == 6                         # tried 6 times, not forever


