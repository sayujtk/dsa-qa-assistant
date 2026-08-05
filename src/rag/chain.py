from __future__ import annotations

from typing import Dict, List

from langchain_core.documents import Document

from configs.config import settings
from src.common.logging import get_logger
from src.inference.generator import generate_answer
from src.rag.retriever import retrieve

logger = get_logger()


def _format_context(docs: List[Document]) -> str:
    """
    Convert retrieved documents into a single prompt context block.
    """
    if not docs:
        return ""

    max_chunks = int(settings.rag_cfg.get("prompting", {}).get("max_context_chunks", 5))
    selected = docs[:max_chunks]

    parts: List[str] = []
    for i, d in enumerate(selected, start=1):
        content = (d.page_content or "").strip()
        if not content:
            continue
        parts.append(f"[Chunk {i}]\n{content}")

    return "\n\n".join(parts).strip()


def _extract_sources(docs: List[Document]) -> List[Dict]:
    """
    Build lightweight source list for API/UI.
    """
    include_sources = bool(settings.rag_cfg.get("prompting", {}).get("include_sources", True))
    if not include_sources:
        return []

    sources: List[Dict] = []
    for d in docs:
        meta = d.metadata or {}
        sources.append(
            {
                "source": meta.get("source", "unknown"),
                "row_id": meta.get("row_id"),
            }
        )
    return sources


def answer_with_rag(
    question: str,
    max_new_tokens: int = 256,
    temperature: float = 0.2,
    top_p: float = 0.9,
) -> Dict:
    """
    End-to-end RAG inference:
      1) retrieve relevant docs
      2) build context
      3) generate answer with context
      4) return answer + sources
    """
    if not question or not question.strip():
        return {"answer": "", "sources": []}

    logger.info("Running RAG pipeline...")
    docs = retrieve(question)
    context = _format_context(docs)

    gen = generate_answer(
        question=question,
        context=context,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
    )

    result = {
        "answer": gen.get("answer", ""),
        "sources": _extract_sources(docs),
        "num_retrieved_docs": len(docs),
    }

    logger.info(f"RAG pipeline complete. Retrieved docs: {len(docs)}")
    return result