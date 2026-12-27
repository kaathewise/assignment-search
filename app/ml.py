from functools import lru_cache

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

SUMMARY_MODEL = "t5-small"


@lru_cache(maxsize=1)
def _embedder() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL, device="cpu")


@lru_cache(maxsize=1)
def _summarizer() -> tuple[AutoTokenizer, AutoModelForSeq2SeqLM]:
    tokenizer = AutoTokenizer.from_pretrained(SUMMARY_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(SUMMARY_MODEL)
    model.eval()
    return tokenizer, model


def preload() -> None:
    """Load embedding and summarization models into cache/memory."""
    _embedder()
    _summarizer()


def embed(text: str) -> bytes:
    """Return a normalized FLOAT32 embedding blob (EMBEDDING_DIM floats). Lazy-loads on first call (not thread-safe on cold start)."""
    vec = _embedder().encode(text, normalize_embeddings=True)
    return np.asarray(vec, dtype=np.float32).tobytes()


def summarize(text: str) -> str:
    """Summarize text with t5-small (texts <60 chars returned whitespace-normalized). Lazy-loads on first call (not thread-safe on cold start)."""
    cleaned = " ".join(text.split())
    if len(cleaned) < 60:
        return cleaned
    tokenizer, model = _summarizer()
    inputs = tokenizer(
        f"summarize: {cleaned}",
        return_tensors="pt",
        truncation=True,
        max_length=512,
    )
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=60,
            min_length=10,
            num_beams=2,
        )
    return tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
