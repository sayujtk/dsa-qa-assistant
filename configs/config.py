from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


# Project root: .../dsa-qa-assistant
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "configs"


def _read_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing config file: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping/dict: {path}")
    return data


class Settings(BaseSettings):
    """
    Runtime + secret settings from .env
    (machine-specific / sensitive values only)
    """

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # .env values
    env: str = Field(default="dev", alias="ENV")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    seed: int = Field(default=42, alias="SEED")

    device: str = Field(default="auto", alias="DEVICE")

    api_host: str = Field(default="0.0.0.0", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")

    hf_token: str = Field(default="", alias="HF_TOKEN")
    hf_home: str = Field(default="artifacts/cache/huggingface", alias="HF_HOME")
    transformers_cache: str = Field(
        default="artifacts/cache/transformers", alias="TRANSFORMERS_CACHE"
    )
    hf_datasets_cache: str = Field(
        default="artifacts/cache/datasets", alias="HF_DATASETS_CACHE"
    )

    wandb_project: str = Field(default="", alias="WANDB_PROJECT")
    wandb_api_key: str = Field(default="", alias="WANDB_API_KEY")

    # YAML-backed configs (loaded post-init)
    model_cfg: Dict[str, Any] = {}
    training_cfg: Dict[str, Any] = {}
    rag_cfg: Dict[str, Any] = {}
    paths_cfg: Dict[str, Any] = {}

    def load_yaml_configs(self) -> None:
        self.model_cfg = _read_yaml(CONFIG_DIR / "model.yaml")
        self.training_cfg = _read_yaml(CONFIG_DIR / "training.yaml")
        self.rag_cfg = _read_yaml(CONFIG_DIR / "rag.yaml")
        self.paths_cfg = _read_yaml(CONFIG_DIR / "paths.yaml")

    def ensure_directories(self) -> None:
        """
        Create commonly used directories from paths config if they don't exist.
        Safe to call multiple times.
        """
        paths_to_create = []

        data = self.paths_cfg.get("data", {})
        artifacts = self.paths_cfg.get("artifacts", {})

        for _, p in data.items():
            if isinstance(p, str):
                paths_to_create.append(PROJECT_ROOT / p)

        for _, p in artifacts.items():
            if isinstance(p, str):
                paths_to_create.append(PROJECT_ROOT / p)

        for p in paths_to_create:
            p.mkdir(parents=True, exist_ok=True)


# Singleton settings object used across project
settings = Settings()
settings.load_yaml_configs()