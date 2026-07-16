from src.common.logging import setup_logger, get_logger
from src.training.trainer import run_sft_training

setup_logger()
logger = get_logger()

if __name__ == "__main__":
    out = run_sft_training()
    logger.info(f"Adapter saved at: {out}")