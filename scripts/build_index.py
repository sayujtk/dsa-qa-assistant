from src.common.logging import setup_logger, get_logger
from src.rag.index import build_faiss_index

setup_logger()
logger = get_logger()

if __name__ == "__main__":
    out = build_faiss_index()
    logger.info(f"FAISS index saved at: {out}")