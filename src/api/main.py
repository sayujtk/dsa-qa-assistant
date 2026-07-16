from __future__ import annotations

from fastapi import FastAPI, HTTPException

from configs.config import settings
from src.api.schemas import AskRequest, AskResponse, HealthResponse
from src.common.logging import get_logger, setup_logger
from src.inference.generator import generate_answer
from src.rag.chain import answer_with_rag

# Initialize logging once at app startup
setup_logger()
logger = get_logger()

app = FastAPI(
    title="DSA QA Assistant API",
    version="1.0.0",
    description="Fine-tuned + RAG-powered DSA question answering API",
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    model_name = settings.model_cfg["model"]["name"]
    return HealthResponse(status="ok", env=settings.env, model=model_name)


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    try:
        if req.use_rag:
            result = answer_with_rag(
                question=req.question,
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature,
                top_p=req.top_p,
            )
        else:
            gen = generate_answer(
                question=req.question,
                context=None,
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature,
                top_p=req.top_p,
            )
            result = {
                "answer": gen.get("answer", ""),
                "sources": [],
                "num_retrieved_docs": 0,
            }

        return AskResponse(
            answer=result.get("answer", ""),
            sources=result.get("sources", []),
            num_retrieved_docs=result.get("num_retrieved_docs", 0),
            model=settings.model_cfg["model"]["name"],
        )
    except Exception as e:
        logger.exception("Failed to process /ask request")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=False,
    )