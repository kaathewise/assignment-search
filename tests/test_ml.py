import numpy as np

from app import ml


def test_embed_returns_normalized_float32_bytes():
    raw = ml.embed("client account portfolio")
    assert isinstance(raw, bytes)
    assert len(raw) == ml.EMBEDDING_DIM * 4

    vec = np.frombuffer(raw, dtype=np.float32)
    assert vec.shape == (ml.EMBEDDING_DIM,)
    assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-4)


def test_embed_semantic_similarity():
    query = np.frombuffer(ml.embed("address proof"), dtype=np.float32)
    related = np.frombuffer(
        ml.embed("Monthly electricity and gas utility bill for residential address"),
        dtype=np.float32,
    )
    unrelated = np.frombuffer(
        ml.embed("Quarterly equity allocation and bond performance review"),
        dtype=np.float32,
    )
    assert float(np.dot(query, related)) > float(np.dot(query, unrelated))


def test_summarize_short_text_unchanged():
    assert ml.summarize("  Short   note  ") == "Short note"


def test_summarize_long_text():
    text = """
        This electricity and gas utility bill is issued by Thames Power Ltd for
        123 Main Street, London, confirming residential service for Jane Smith
        for the billing period of October 2025 with a total amount due of 142.50 GBP.
    """
    summary = ml.summarize(text)
    assert summary
    assert len(summary) < len(text)


def test_long_document_embed_and_summarize():
    long_text = " ".join(
        [
            "This electricity and gas utility bill is issued by Thames Power Ltd for "
            "123 Main Street, London, confirming residential service for Jane Smith."
        ]
        * 30
    )

    raw = ml.embed(long_text)
    assert len(raw) == ml.EMBEDDING_DIM * 4
    vec = np.frombuffer(raw, dtype=np.float32)
    assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-4)

    summary = ml.summarize(long_text)
    assert summary
    assert len(summary) < len(long_text)
