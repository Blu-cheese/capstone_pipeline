"""
MiniLM sentence embeddings (all-MiniLM-L6-v2, 384 dims, unit-normalised), the
same model family as Track B. Loaded once, lazily, on CPU. Windows top out at
237 word pieces, under the model's 256 limit, so nothing is truncated.
"""
import os
import threading
from typing import List

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DIMENSIONS = 384

_model = None


_model_lock = threading.Lock()


def get_model():
    global _model
    with _model_lock:                 # the startup warm-up and a first question may race
        return _load()


def _load():
    global _model
    if _model is None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")   # cached locally; never download at runtime
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(MODEL_NAME, device="cpu")
    return _model


def loaded() -> bool:
    """True once MiniLM is in memory (the startup warm-up or a first question)."""
    return _model is not None


def embed(texts: List[str]) -> List[List[float]]:
    vecs = get_model().encode(texts, batch_size=16, normalize_embeddings=True,
                              show_progress_bar=False)
    return [[float(x) for x in v] for v in vecs]
