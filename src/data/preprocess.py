from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from configs.config import settings
from src.common.logging import get_logger
from src.common.utils import ensure_dir, resolve_path, set_seed

logger = get_logger()


def clean_text(text: str) -> str:
    """
    Basic normalization for training text.
    """
    text = text.strip()
    text = re.sub(r"\r\n?", "\n", text)          # normalize newlines
    text = re.sub(r"[ \t]+", " ", text)          # collapse spaces/tabs
    text = re.sub(r"\n{3,}", "\n\n", text)       # max double newline
    return text


def to_sft_text(question: str, answer: str) -> str:
    """
    Convert QA pair into instruction-tuning text format.
    """
    question = clean_text(question)
    answer = clean_text(answer)
    return f"### Question:\n{question}\n\n### Answer:\n{answer}"


def read_qa_csv(csv_path: str | Path) -> pd.DataFrame:
    """
    Read QA CSV with expected columns: question, answer
    """
    path = resolve_path(str(csv_path))
    if not path.exists():
        raise FileNotFoundError(f"Input CSV not found: {path}")

    df = pd.read_csv(path)
    required = {"question", "answer"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Missing required columns: {missing}. Found: {list(df.columns)}")

    df = df.dropna(subset=["question", "answer"]).copy()
    df["question"] = df["question"].astype(str)
    df["answer"] = df["answer"].astype(str)
    logger.info(f"Loaded {len(df)} rows from {path}")
    return df


def build_sft_records(df: pd.DataFrame) -> List[Dict[str, str]]:
    """
    Create [{"text": "..."}] records for SFT.
    """
    records: List[Dict[str, str]] = []
    for _, row in df.iterrows():
        text = to_sft_text(row["question"], row["answer"])
        records.append({"text": text})
    return records


def split_records(
    records: List[Dict[str, str]],
    test_size: float = 0.1,
    seed: int | None = None,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """
    Train/validation split.
    """
    if len(records) < 2:
        raise ValueError("Need at least 2 records to split train/validation.")
    effective_seed = set_seed(seed)
    train, val = train_test_split(
        records, test_size=test_size, random_state=effective_seed, shuffle=True
    )
    return train, val


def write_jsonl(records: Iterable[Dict], out_path: str | Path) -> Path:
    """
    Write iterable of dicts to .jsonl
    """
    path = resolve_path(str(out_path))
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return path


def run_preprocessing(
    input_csv: str | Path,
    test_size: float = 0.1,
) -> Dict[str, Path]:
    """
    End-to-end preprocessing:
      CSV(question, answer) -> train.jsonl / val.jsonl
    """
    df = read_qa_csv(input_csv)
    records = build_sft_records(df)
    train_records, val_records = split_records(records, test_size=test_size, seed=settings.seed)

    processed_dir = resolve_path(settings.paths_cfg["data"]["processed_dir"])
    sft_dir = ensure_dir(str(processed_dir / "sft"))

    train_path = write_jsonl(train_records, sft_dir / "train.jsonl")
    val_path = write_jsonl(val_records, sft_dir / "val.jsonl")

    logger.info(f"Wrote train set: {train_path} ({len(train_records)} rows)")
    logger.info(f"Wrote val set:   {val_path} ({len(val_records)} rows)")

    return {"train": train_path, "validation": val_path}