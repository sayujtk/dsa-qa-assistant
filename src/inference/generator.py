from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from configs.config import settings
from src.common.logging import get_logger
from src.common.utils import get_device, resolve_path

logger = get_logger()


def _inference_model_dir() -> str:
    """
    Prefer merged model for inference.
    Fallback to base model if merged model not present yet.
    """
    merged_dir = resolve_path(settings.model_cfg["artifacts"]["merged_model_dir"])
    if merged_dir.exists():
        return str(merged_dir)
    return settings.model_cfg["model"]["name"]


def _torch_dtype_for_device(device: str) -> torch.dtype:
    if device == "cuda":
        return torch.float16
    return torch.float32


@lru_cache(maxsize=1)
def get_tokenizer():
    model_ref = _inference_model_dir()
    tok = AutoTokenizer.from_pretrained(model_ref, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return tok


@lru_cache(maxsize=1)
def get_model():
    model_ref = _inference_model_dir()
    device = get_device()

    logger.info(f"Loading inference model from: {model_ref} | device={device}")

    model = AutoModelForCausalLM.from_pretrained(
        model_ref,
        torch_dtype=_torch_dtype_for_device(device),
        device_map="auto" if device == "cuda" else None,
    )
    model.eval()
    return model


def _build_prompt(question: str, context: Optional[str] = None) -> str:
    if context and context.strip():
        return (
            "You are a DSA assistant. Use the provided context if relevant.\n\n"
            f"Context:\n{context.strip()}\n\n"
            f"Question:\n{question.strip()}\n\n"
            "Answer clearly with explanation, complexity, and (if useful) sample code."
        )
    return (
        "You are a DSA assistant.\n\n"
        f"Question:\n{question.strip()}\n\n"
        "Answer clearly with explanation, complexity, and (if useful) sample code."
    )


@torch.inference_mode()
def generate_answer(
    question: str,
    context: Optional[str] = None,
    max_new_tokens: int = 256,
    temperature: float = 0.2,
    top_p: float = 0.9,
) -> Dict[str, str]:
    if not question or not question.strip():
        return {"answer": ""}

    tokenizer = get_tokenizer()
    model = get_model()

    prompt = _build_prompt(question, context=context)
    inputs = tokenizer(prompt, return_tensors="pt")

    # Move tensors to model device
    model_device = next(model.parameters()).device
    inputs = {k: v.to(model_device) for k, v in inputs.items()}

    do_sample = temperature > 0

    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature if do_sample else None,
        top_p=top_p if do_sample else None,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Attempt to remove prompt echo
    answer = decoded[len(prompt):].strip() if decoded.startswith(prompt) else decoded.strip()

    logger.info("Generated answer successfully.")
    return {"answer": answer}