"""Typed settings loaded from defaults, an optional config.toml, then AR_* environment variables."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Mapping

from pydantic import BaseModel, ConfigDict, Field, field_validator

ENV_PREFIX = "AR_"


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ollama_url: str = "http://127.0.0.1:11434"
    gen_model: str = "llama3.1:8b"
    judge_model: str | None = None
    embed_model: str = "nomic-embed-text"

    host: str = "127.0.0.1"
    port: int = Field(8000, ge=1, le=65535)
    web_origin: str = "http://localhost:3000"

    k: int = Field(5, ge=1, le=50)
    chunk_tokens: int = Field(250, ge=20, le=1000)
    overlap: float = Field(0.15, ge=0.0, lt=0.5)

    t_retrieval: float = Field(0.0, ge=-1.0, le=1.0)
    t_support: float = Field(0.5, ge=0.0, le=1.01)
    max_retries: int = Field(2, ge=0, le=5)
    max_llm_calls: int = Field(12, ge=1, le=100)

    num_ctx: int = Field(8192, ge=1024)
    timeout_s: float = Field(60.0, gt=0)
    first_timeout_s: float = Field(180.0, gt=0)

    db_path: str = "data/index.db"
    index_path: str = "data/index.faiss"
    cache_dir: str = "data/llm_cache"
    allowed_root: str = "data/docs"
    eval_json_path: str = "web/public/eval.json"

    max_file_bytes: int = Field(2_000_000, ge=1)
    max_chunks: int = Field(20_000, ge=1)
    max_body_bytes: int = Field(3_000_000, ge=1)

    @field_validator("ollama_url", "web_origin")
    @classmethod
    def _http_url(cls, v: str) -> str:
        if not v.startswith(("http://", "https://")):
            raise ValueError("must start with http:// or https://")
        return v.rstrip("/")


def load_settings(
    env: Mapping[str, str] | None = None, config_path: str | Path | None = "config.toml"
) -> Settings:
    """Defaults < config.toml < environment. Empty environment values are ignored."""
    env = os.environ if env is None else env
    values: dict[str, object] = {}
    if config_path is not None and Path(config_path).is_file():
        with open(config_path, "rb") as fh:
            values.update(tomllib.load(fh))
    for name in Settings.model_fields:
        raw = env.get(ENV_PREFIX + name.upper())
        if raw is not None and raw.strip() != "":
            values[name] = raw.strip()
    return Settings(**values)
