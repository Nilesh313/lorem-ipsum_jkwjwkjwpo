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
    ollama_model: str = "llama3.2:3b"

    # Example prices (USD per million tokens) for the ESTIMATED cost shown in responses and the UI.
    # A local Ollama model costs nothing per call; these show what the same tokens would cost on a
    # hosted model. Defaults are illustrative; set them to your provider's current prices.
    cost_per_1m_input_tokens: float = 0.15
    cost_per_1m_output_tokens: float = 0.60


@lru_cache
def get_settings() -> Settings:
    return Settings()