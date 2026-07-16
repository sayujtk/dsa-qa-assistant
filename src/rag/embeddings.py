from __future__ import annotations

from functools import lru_cache
from typing import List

from langchain_huggingface import HuggingFaceEmbeddings

from configs.config import settings
from src.common.logging import get_logger

logger = get_logger()


def _embedding_model_name() -> str:
    return settings.rag_cfg["embeddings"]["model_name"]


def _normalize_embeddings() -> bool:
    return bool(settings.rag_cfg["embeddings"].get("normalize_embeddings", True))


@lru_cache(maxsize=1)
def get_embedding_model() -> HuggingFaceEmbeddings:
    """
    Singleton embedding model loader.
    """
    model_name = _embedding_model_name()
    normalize = _normalize_embeddings()

    logger.info(
        f"Loading embedding model: {model_name} | normalize_embeddings={normalize}"
    )

    model = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},  # keep simple/portable; can make configurable later
        encode_kwargs={"normalize_embeddings": normalize},
    )
    return model


def embed_documents(texts: List[str]) -> List[List[float]]:
    """
    Embed a list of documents.
    """
    if not texts:
        return []
    emb = get_embedding_model()
    return emb.embed_documents(texts)


def embed_query(query: str) -> List[float]:
    """
    Embed a single query string.
    """
    emb = get_embedding_model()
    return emb.embed_query(query)