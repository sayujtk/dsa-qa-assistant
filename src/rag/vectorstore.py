from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS

from configs.config import settings
from src.common.logging import get_logger
from src.common.utils import ensure_dir, resolve_path
from src.rag.embeddings import get_embedding_model

logger = get_logger()


def _paths() -> Tuple[Path, Path]:
    """
    Returns (index_dir, metadata_dir)
    """
    index_dir = resolve_path(settings.rag_cfg["vectorstore"]["index_dir"])
    metadata_dir = resolve_path(settings.rag_cfg["vectorstore"]["metadata_dir"])
    ensure_dir(str(index_dir))
    ensure_dir(str(metadata_dir))
    return index_dir, metadata_dir


def _metadata_file() -> Path:
    _, metadata_dir = _paths()
    return metadata_dir / "store_meta.json"


def create_vectorstore(documents: List[Document]) -> FAISS:
    """
    Build FAISS vectorstore from documents.
    """
    if not documents:
        raise ValueError("No documents provided to create_vectorstore().")

    logger.info(f"Creating FAISS vectorstore with {len(documents)} documents...")
    embeddings = get_embedding_model()
    vs = FAISS.from_documents(documents, embeddings)
    logger.info("FAISS vectorstore created.")
    return vs


def save_vectorstore(vs: FAISS) -> Path:
    """
    Persist FAISS index locally.
    """
    index_dir, _ = _paths()
    vs.save_local(str(index_dir))
    logger.info(f"Saved FAISS index to: {index_dir}")
    return index_dir


def load_vectorstore() -> FAISS:
    """
    Load FAISS index from disk.
    """
    index_dir, _ = _paths()
    embeddings = get_embedding_model()

    # allow_dangerous_deserialization=True is required by langchain FAISS loader for local pickle
    vs = FAISS.load_local(
        folder_path=str(index_dir),
        embeddings=embeddings,
        allow_dangerous_deserialization=True,
    )
    logger.info(f"Loaded FAISS index from: {index_dir}")
    return vs


def save_metadata(doc_count: int) -> Path:
    """
    Save lightweight metadata for inspection/debugging.
    """
    meta_path = _metadata_file()
    payload = {
        "provider": settings.rag_cfg["vectorstore"].get("provider", "faiss"),
        "index_type": settings.rag_cfg["vectorstore"].get("index_type", "IndexFlatIP"),
        "embedding_model": settings.rag_cfg["embeddings"]["model_name"],
        "normalize_embeddings": settings.rag_cfg["embeddings"].get("normalize_embeddings", True),
        "doc_count": doc_count,
    }
    meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info(f"Saved vectorstore metadata to: {meta_path}")
    return meta_path


def vectorstore_exists() -> bool:
    """
    Check whether saved FAISS artifacts exist.
    """
    index_dir, _ = _paths()
    faiss_file = index_dir / "index.faiss"
    pkl_file = index_dir / "index.pkl"
    return faiss_file.exists() and pkl_file.exists()