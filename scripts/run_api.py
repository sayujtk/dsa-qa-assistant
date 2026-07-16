import uvicorn

from configs.config import settings
from src.common.logging import setup_logger

setup_logger()

if __name__ == "__main__":
    uvicorn.run(
        "src.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=False,
    )