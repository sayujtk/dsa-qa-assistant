from __future__ import annotations

import json
from pathlib import Path
from typing import List

from langchain_core.documents import Document

from configs.config import settings
from src.common.logging import get_logger
from src.common.utils import resolve_path
from src.rag.vectorstore import create_vectorstore, save_metadata, save_vectorstore

logger = get_logger()


def _read_jsonl(path: Path) -> List[dict]:
    if not path.exists():
        raise FileNotFoundError(f"JSONL file not found: {path}")
    rows: List[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _load_source_records() -> List[dict]:
    """
    Prefer train split for indexing by default (can be extended to include val later).
    """
    train_file = resolve_path(settings.training_cfg["data"]["train_file"])
    rows = _read_jsonl(train_file)
    logger.info(f"Loaded {len(rows)} rows for indexing from: {train_file}")
    return rows


def _to_documents(rows: List[dict]) -> List[Document]:
    text_field = settings.training_cfg["data"].get("text_field", "text")
    docs: List[Document] = []

    for i, row in enumerate(rows):
        text = row.get(text_field, "")
        if not isinstance(text, str) or not text.strip():
            continue

        docs.append(
            Document(
                page_content=text.strip(),
                metadata={
                    "source": "train.jsonl",
                    "row_id": i,
                },
            )
        )

    return docs


def build_faiss_index() -> Path:
    """
    End-to-end FAISS index build:
      JSONL -> Documents -> FAISS -> save
    """
    rows = _load_source_records()
    docs = _to_documents(rows)

    if not docs:
        raise ValueError("No valid documents found to index.")

    logger.info(f"Building FAISS index for {len(docs)} documents...")
    vs = create_vectorstore(docs)
    index_dir = save_vectorstore(vs)
    save_metadata(doc_count=len(docs))

    logger.info(f"Index build complete. Saved at: {index_dir}")
    return index_dir


if __name__ == "__main__":
    out = build_faiss_index()
    print(f"FAISS index saved at: {out}")