def test_pytest_works():
    assert 1 + 1 == 2


def test_package_imports():
    from rag_production_agent.embeddings import estimate_tokens

    assert estimate_tokens("hello") > 1
