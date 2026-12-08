from rag_production_agent.models import SearchResult
from rag_production_agent.rag import NO_CONTEXT_ANSWER, answer, generate, index_chunks, point_ids, search
from rag_production_agent.vector_store import VectorStore


# -------- test -- point_ids()
def test_same_input_give_same_ids():
    first = point_ids("report.pdf", 0, 3)
    second = point_ids("report.pdf", 0, 3)
    assert first == second


def test_differennt_input_give_different_ids():
    first = point_ids("report1.pdf", 0, 3)
    second = point_ids("report2.pdf", 0, 3)
    assert set(first).isdisjoint(second)


def test_batches_give_the_same_ids_as_all_at_once():
    first = point_ids("report.pdf", 0, 2)
    second = point_ids("report.pdf", 2, 3)
    combined = point_ids("report.pdf", 0, 5)
    assert first + second == combined


# -------- test -- index_chunks()
class FakeEmbedder:
    def __init__(self):
        self.calls = []

    def embed(self, texts):
        self.calls.append(texts)
        return [[0.1, 0.2] for _ in texts]  # one tiny "vector" per text, real ones have 3072 numbers


class FakeStore:
    def __init__(self):
        self.upserts = []

    def upsert(self, ids, vectors, payloads):
        self.upserts.append((ids, vectors, payloads))  # remember exactly what would be saved


def test_no_chunks_store_nothing():
    embedder = FakeEmbedder()
    store = FakeStore()

    count = index_chunks([], "report.pdf", embedder=embedder, store=store)

    assert count == 0
    assert embedder.calls == []
    assert store.upserts == []


def test_chunks_stored():
    embedder = FakeEmbedder()
    store = FakeStore()

    count = index_chunks(["Side effects…", "Storage…"], "report.pdf", offset=2, embedder=embedder, store=store)

    assert count == 2
    assert embedder.calls == [["Side effects…", "Storage…"]]
    assert store.upserts == [
        (
            point_ids("report.pdf", 2, 2),
            [[0.1, 0.2], [0.1, 0.2]],
            [
                {"source": "report.pdf", "text": "Side effects…", "chunk_index": 2},
                {"source": "report.pdf", "text": "Storage…", "chunk_index": 3},
            ],
        )
    ]


# -------- test -- search()
class KeywordEmbedder:
    """Texts about doses point one way, everything else points the other way."""

    def embed(self, texts):
        return [[1.0, 0.0] if "dose" in t.lower() else [0.0, 1.0] for t in texts]


def test_search_finds_the_relevant_chunk_first():
    embedder = KeywordEmbedder()
    store = VectorStore(":memory:", "test", dim=2)
    index_chunks(["Store it in the fridge", "The dose is 0.25 mg"], "ozempic.pdf", embedder=embedder, store=store)

    results = search("What is the dose?", top_k=2, embedder=embedder, store=store)

    assert results[0].text == "The dose is 0.25 mg"
    assert results[0].source == "ozempic.pdf"


def test_search_top_k_limits_retrieved_chunks():
    embedder = KeywordEmbedder()
    store = VectorStore(":memory:", "test", dim=2)
    index_chunks(
        ["Store it in the fridge", "The dose is 0.25 mg", "Side effects include nausea"],
        "ozempic.pdf",
        embedder=embedder,
        store=store,
    )

    results = search("What is the dose?", top_k=1, embedder=embedder, store=store)

    assert len(results) == 1
    assert results[0].text == "The dose is 0.25 mg"
    assert results[0].source == "ozempic.pdf"


# -------- test -- generate()
class FakeLLM:
    def __init__(self):
        self.calls = []  # remembers what it was asked (a "spy")

    def generate(self, question, contexts):
        self.calls.append((question, contexts))  # write down the call
        return "fake answer"  # always the same, so we can assert on it


def test_no_results_skip_the_llm():
    fake = FakeLLM()

    result = generate("What is the dose?", [], llm=fake)

    assert result.answer == NO_CONTEXT_ANSWER
    assert fake.calls == []  # the LLM was never asked


def test_llm_answers_from_the_retrieved_texts():
    results = [
        SearchResult(text="Ozempic dose is 0.25 mg", source="ozempic.pdf", score=0.9),
        SearchResult(text="Increase to 0.5 mg after 4 weeks", source="ozempic.pdf", score=0.65),
    ]
    LLM = FakeLLM()
    result = generate("What is the dose?", results, llm=LLM)

    assert result.answer == "fake answer"
    assert LLM.calls == [("What is the dose?", ["Ozempic dose is 0.25 mg", "Increase to 0.5 mg after 4 weeks"])]


def test_llm_answers_from_two_retrieved_texts():
    results = [
        SearchResult(text="Ozempic dose is 0.25 mg", source="ozempic.pdf", score=0.9),
        SearchResult(text="Increase to 0.4 mg after 2 weeks", source="FDA.pdf", score=0.8),
        SearchResult(text="Increase to 0.5 mg after 4 weeks", source="ozempic.pdf", score=0.65),
    ]
    fake = FakeLLM()
    result = generate("What is the dose?", results, llm=fake)
    assert result.sources == ["ozempic.pdf", "FDA.pdf"]  # the LLM was never


# -------- test -- answer()
def test_answer_responds_as_expected():
    embedder = KeywordEmbedder()
    store = VectorStore(":memory:", "test", dim=2)
    LLM = FakeLLM()
    index_chunks(
        ["Store it in the fridge", "The dose is 0.25 mg", "Side effects might cause nausea"],
        "ozempic.pdf",
        embedder=embedder,
        store=store,
    )
    # results = search("What is the dose?", top_k=1, embedder=embedder, store=store)

    result = answer("What is the dose?", top_k=1, embedder=embedder, store=store, llm=LLM)

    assert LLM.calls == [("What is the dose?", ["The dose is 0.25 mg"])]
    assert result.answer == "fake answer"
    assert result.sources == ["ozempic.pdf"]
