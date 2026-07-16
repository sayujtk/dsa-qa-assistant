from src.common.logging import setup_logger, get_logger
from src.training.merge import merge_lora_adapter

setup_logger()
logger = get_logger()

if __name__ == "__main__":
    out = merge_lora_adapter()
    logger.info(f"Merged model saved at: {out}")