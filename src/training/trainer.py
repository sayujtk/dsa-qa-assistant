from __future__ import annotations

from pathlib import Path

from transformers import TrainingArguments
from trl import SFTTrainer

from configs.config import settings
from src.common.logging import get_logger
from src.common.utils import ensure_dir, resolve_path, set_seed
from src.data.loader import load_sft_dataset
from src.training.model import load_model_and_tokenizer

logger = get_logger()


def build_training_arguments() -> TrainingArguments:
    cfg = settings.training_cfg["trainer"]
    exp_cfg = settings.training_cfg["experiment"]

    output_dir = resolve_path(exp_cfg["output_dir"])
    ensure_dir(str(output_dir))

    args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=cfg.get("num_train_epochs", 2),
        per_device_train_batch_size=cfg.get("per_device_train_batch_size", 1),
        per_device_eval_batch_size=cfg.get("per_device_eval_batch_size", 1),
        gradient_accumulation_steps=cfg.get("gradient_accumulation_steps", 8),
        learning_rate=cfg.get("learning_rate", 2e-4),
        lr_scheduler_type=cfg.get("lr_scheduler_type", "cosine"),
        warmup_ratio=cfg.get("warmup_ratio", 0.03),
        weight_decay=cfg.get("weight_decay", 0.01),
        max_grad_norm=cfg.get("max_grad_norm", 1.0),
        logging_steps=cfg.get("logging_steps", 10),
        eval_steps=cfg.get("eval_steps", 100),
        save_steps=cfg.get("save_steps", 100),
        save_total_limit=cfg.get("save_total_limit", 2),
        bf16=cfg.get("bf16", False),
        fp16=cfg.get("fp16", True),
        gradient_checkpointing=cfg.get("gradient_checkpointing", True),
        optim=cfg.get("optim", "paged_adamw_8bit"),
        report_to=cfg.get("report_to", "none"),
        evaluation_strategy="steps",
        save_strategy="steps",
        logging_strategy="steps",
        seed=settings.seed,
    )
    return args


def run_sft_training() -> Path:
    """
    End-to-end SFT training.
    Returns path to adapter output directory.
    """
    set_seed(settings.seed)
    logger.info("Starting SFT training pipeline...")

    dataset = load_sft_dataset()
    model, tokenizer = load_model_and_tokenizer()

    tcfg = settings.training_cfg
    sft_cfg = tcfg.get("sft_trainer", {})
    data_cfg = tcfg["data"]

    training_args = build_training_arguments()

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        dataset_text_field=sft_cfg.get("dataset_text_field", data_cfg.get("text_field", "text")),
        max_seq_length=sft_cfg.get("max_seq_length", data_cfg.get("max_seq_length", 1024)),
        packing=data_cfg.get("packing", False),
        args=training_args,
    )

    trainer.train()

    adapter_dir = resolve_path(settings.model_cfg["artifacts"]["adapter_output_dir"])
    ensure_dir(str(adapter_dir))
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    logger.info(f"Training complete. Adapter saved to: {adapter_dir}")
    return adapter_dir


if __name__ == "__main__":
    run_sft_training()