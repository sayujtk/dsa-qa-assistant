from __future__ import annotations

from typing import List

from langchain.schema import Document

from configs.config import settings
from src.common.logging import get_logger
from src.rag.vectorstore import load_vectorstore, vectorstore_exists

logger = get_logger()


def get_retriever():
    """
    Build a retriever from persisted FAISS vectorstore.
    """
    if not vectorstore_exists():
        raise FileNotFoundError(
            "FAISS index not found. Build the index first before retrieval."
        )

    vs = load_vectorstore()
    r_cfg = settings.rag_cfg["retrieval"]

    top_k = int(r_cfg.get("top_k", 5))
    fetch_k = int(r_cfg.get("fetch_k", max(20, top_k * 4)))
    score_threshold = r_cfg.get("score_threshold", None)

    search_kwargs = {"k": top_k, "fetch_k": fetch_k}
    search_type = "similarity"

    # If threshold is configured, use similarity_score_threshold mode
    if score_threshold is not None:
        search_type = "similarity_score_threshold"
        search_kwargs["score_threshold"] = float(score_threshold)

    retriever = vs.as_retriever(
        search_type=search_type,
        search_kwargs=search_kwargs,
    )

    logger.info(
        f"Retriever ready | search_type={search_type} | "
        f"k={top_k}, fetch_k={fetch_k}, score_threshold={score_threshold}"
    )
    return retriever


def retrieve(query: str) -> List[Document]:
    """
    Convenience function to retrieve relevant docs.
    """
    if not query or not query.strip():
        return []

    retriever = get_retriever()
    docs = retriever.get_relevant_documents(query)

    logger.info(f"Retrieved {len(docs)} documents for query.")
    return docs