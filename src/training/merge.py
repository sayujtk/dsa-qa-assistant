from __future__ import annotations

from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from configs.config import settings
from src.common.logging import get_logger
from src.common.utils import ensure_dir, resolve_path

logger = get_logger()


def merge_lora_adapter() -> Path:
    """
    Merge trained LoRA adapter into base model and save merged model for inference.
    Returns merged model directory path.
    """
    model_name = settings.model_cfg["model"]["name"]
    adapter_dir = resolve_path(settings.model_cfg["artifacts"]["adapter_output_dir"])
    merged_dir = resolve_path(settings.model_cfg["artifacts"]["merged_model_dir"])

    if not adapter_dir.exists():
        raise FileNotFoundError(
            f"Adapter directory not found: {adapter_dir}. "
            f"Run training first to create LoRA adapters."
        )

    ensure_dir(str(merged_dir))
    logger.info(f"Loading base model: {model_name}")
    logger.info(f"Loading adapter from: {adapter_dir}")

    # Load base model in full precision for stable merge
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )

    peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    merged_model = peft_model.merge_and_unload()

    tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir), use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    logger.info(f"Saving merged model to: {merged_dir}")
    merged_model.save_pretrained(str(merged_dir))
    tokenizer.save_pretrained(str(merged_dir))

    logger.info("LoRA merge complete.")
    return merged_dir


if __name__ == "__main__":
    out = merge_lora_adapter()
    print(f"Merged model saved at: {out}")