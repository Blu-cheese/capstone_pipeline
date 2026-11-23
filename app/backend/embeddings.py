"""
MiniLM sentence embeddings (all-MiniLM-L6-v2, 384 dims, unit-normalised), the
same model family as Track B. Loaded once, lazily, on CPU. Windows top out at
237 word pieces, under the model's 256 limit, so nothing is truncated.
"""
import os
from typing import List

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DIMENSIONS = 384

_model = None


def get_model():
    global _model
    if _model is None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")   # cached locally; never download at runtime
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(MODEL_NAME, device="cpu")
    return _model


def embed(texts: List[str]) -> List[List[float]]:
    vecs = get_model().encode(texts, batch_size=16, normalize_embeddings=True,
                              show_progress_bar=False)
    return [[float(x) for x in v] for v in vecs]
