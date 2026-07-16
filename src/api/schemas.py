from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User question")
    use_rag: bool = Field(default=True, description="Whether to use retrieval-augmented generation")
    max_new_tokens: int = Field(default=256, ge=16, le=2048)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)


class SourceItem(BaseModel):
    source: str = "unknown"
    row_id: Optional[int] = None


class AskResponse(BaseModel):
    answer: str
    sources: List[SourceItem] = []
    num_retrieved_docs: int = 0
    model: Optional[str] = None


class HealthResponse(BaseModel):
    status: str = "ok"
    env: str
    model: str