"""Application settings, read from environment variables or a .env file."""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    db_path: str = "data/movies.db"
    log_level: str = "INFO"

    # Which LLM generates the final answer. "none" uses a plain template answer.
    llm_provider: Literal["openai", "ollama", "none"] = "ollama"
    llm_timeout_seconds: float = 30.0

    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"

    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_model: str = "llama3.1:8b"


@lru_cache
def get_settings() -> Settings:
    return Settings()
