"""Global configuration for Fin-ChatBI."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path


@dataclass
class Settings:
    """Centralized runtime settings."""

    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[1])
    db_path: Path = field(
        default_factory=lambda: Path(__file__).resolve().parents[1] / "fin_warehouse.db"
    )
    # Simulated business system date & T-1 ETL batch version
    system_date: date = date(2026, 12, 8)
    latest_batch_date: date = date(2026, 12, 7)
    batch_id: str = "BATCH_20261207_T1"

    # LLM configuration (OpenAI-compatible: OpenAI / Qwen / DeepSeek / vLLM)
    llm_mode: str = field(default_factory=lambda: os.getenv("FIN_CHATBI_LLM_MODE", "mock"))
    llm_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    llm_base_url: str = field(default_factory=lambda: os.getenv("LLM_BASE_URL", ""))
    llm_model_large: str = field(
        default_factory=lambda: os.getenv("LLM_MODEL_LARGE", "qwen-max")
    )
    llm_model_small: str = field(
        default_factory=lambda: os.getenv("LLM_MODEL_SMALL", "qwen-turbo")
    )

    # Engine & Safety guardrails
    max_sql_retries: int = 2
    default_row_limit: int = 100
    max_row_limit: int = 500
    max_estimated_scan_rows: int = 50_000
    semantic_cache_threshold: float = 0.92
    max_agent_steps: int = 5
    sandbox_timeout_seconds: int = 5


settings = Settings()
