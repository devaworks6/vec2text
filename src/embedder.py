import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from fastembed import TextEmbedding

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-small-en-v1.5")


@lru_cache(maxsize=1)
def _get_model() -> TextEmbedding:
    return TextEmbedding(model_name=EMBEDDING_MODEL_NAME)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Vectorize a list of strings using the configured open-source embedding model."""
    if not texts:
        return []
    model = _get_model()
    return [vec.tolist() for vec in model.embed(texts)]
