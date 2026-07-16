from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from datasets import Dataset, DatasetDict, load_dataset

from configs.config import settings
from src.common.logging import get_logger
from src.common.utils import resolve_path

logger = get_logger()


def _validate_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    if path.suffix.lower() != ".jsonl":
        raise ValueError(f"Expected a .jsonl file, got: {path}")


def load_sft_dataset() -> DatasetDict:
    """
    Load train/val JSONL files as Hugging Face DatasetDict.
    Expected schema per line: {"text": "..."} (or configured text field).
    """
    train_file = resolve_path(settings.training_cfg["data"]["train_file"])
    eval_file = resolve_path(settings.training_cfg["data"]["eval_file"])

    _validate_file(train_file)
    _validate_file(eval_file)

    logger.info(f"Loading train dataset from: {train_file}")
    logger.info(f"Loading eval dataset from:  {eval_file}")

    ds = load_dataset(
        "json",
        data_files={
            "train": str(train_file),
            "validation": str(eval_file),
        },
    )

    text_field = settings.training_cfg["data"].get("text_field", "text")
    for split in ["train", "validation"]:
        if text_field not in ds[split].column_names:
            raise KeyError(
                f"Missing required text field '{text_field}' in split '{split}'. "
                f"Columns found: {ds[split].column_names}"
            )

    logger.info(
        f"Loaded dataset: train={len(ds['train'])} rows, validation={len(ds['validation'])} rows"
    )
    return ds


def preview_samples(split: Dataset, n: int = 3) -> List[Dict]:
    """
    Return first n samples from a dataset split for quick inspection.
    """
    n = min(n, len(split))
    return [split[i] for i in range(n)]


def get_texts(split: Dataset, text_field: str = "text") -> List[str]:
    """
    Extract text column from a dataset split.
    """
    if text_field not in split.column_names:
        raise KeyError(f"'{text_field}' not found. Available columns: {split.column_names}")
    return split[text_field]