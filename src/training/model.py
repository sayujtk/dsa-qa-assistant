from __future__ import annotations

from typing import Tuple

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

from configs.config import settings
from src.common.logging import get_logger
from src.common.utils import get_device

logger = get_logger()


def _get_torch_dtype(dtype_str: str) -> torch.dtype:
    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    key = dtype_str.lower().strip()
    if key not in mapping:
        raise ValueError(f"Unsupported dtype '{dtype_str}'. Use one of {list(mapping.keys())}")
    return mapping[key]


def build_tokenizer():
    model_name = settings.model_cfg["model"]["name"]
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

    # For many causal LMs, pad token may be absent
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"
    logger.info(f"Tokenizer loaded: {model_name}")
    return tokenizer


def _build_bnb_config() -> BitsAndBytesConfig | None:
    q_cfg = settings.model_cfg.get("quantization", {})
    use_qlora = q_cfg.get("use_qlora", False)
    load_in_4bit = q_cfg.get("load_in_4bit", False)

    if not (use_qlora and load_in_4bit):
        return None

    compute_dtype = _get_torch_dtype(q_cfg.get("bnb_4bit_compute_dtype", "float16"))
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=q_cfg.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_use_double_quant=q_cfg.get("bnb_4bit_use_double_quant", True),
        bnb_4bit_compute_dtype=compute_dtype,
    )
    return bnb_config


def build_base_model():
    model_name = settings.model_cfg["model"]["name"]
    trust_remote_code = settings.model_cfg["model"].get("trust_remote_code", False)
    bnb_config = _build_bnb_config()

    device = get_device()
    device_map = "auto" if device == "cuda" else None

    logger.info(
        f"Loading base model: {model_name} | qlora={bnb_config is not None} | device={device}"
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=trust_remote_code,
        quantization_config=bnb_config,
        device_map=device_map,
    )

    # Needed by training utils/checkpointing in many setups
    model.config.use_cache = False
    return model


def apply_lora(model):
    lora_cfg = settings.model_cfg.get("lora", {})
    use_lora = lora_cfg.get("use_lora", True)

    if not use_lora:
        logger.warning("LoRA disabled in config. Returning base model.")
        return model

    # If quantized model, prepare for k-bit training
    if settings.model_cfg.get("quantization", {}).get("use_qlora", False):
        model = prepare_model_for_kbit_training(model)

    peft_config = LoraConfig(
        r=lora_cfg.get("r", 16),
        lora_alpha=lora_cfg.get("alpha", 32),
        lora_dropout=lora_cfg.get("dropout", 0.05),
        bias=lora_cfg.get("bias", "none"),
        task_type=lora_cfg.get("task_type", "CAUSAL_LM"),
        target_modules=lora_cfg.get(
            "target_modules",
            ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"],
        ),
    )

    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    logger.info("LoRA adapters attached successfully.")
    return model


def load_model_and_tokenizer() -> Tuple:
    tokenizer = build_tokenizer()
    model = build_base_model()
    model = apply_lora(model)
    return model, tokenizer