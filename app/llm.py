"""LLM provider layer.

Ollama exposes an OpenAI-compatible API, so a single client class serves both providers;
only the base URL, API key and model name differ. The rest of the app depends on the
small LLMClient interface, which makes providers easy to swap and to fake in tests.
"""

import logging
import time
from dataclasses import dataclass
from typing import Protocol

import openai
from openai import OpenAI

from app.config import Settings

logger = logging.getLogger(__name__)


class LLMError(Exception):
    """Any failure talking to the LLM (network, timeout, rate limit, bad response)."""


@dataclass
class LLMResult:
    text: str
    provider: str
    model: str
    latency_ms: int
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class LLMClient(Protocol):
    provider: str
    model: str

    def complete(self, system: str, user: str, json_mode: bool = False) -> LLMResult: ...


class OpenAICompatibleClient:
    def __init__(self, provider: str, model: str, base_url: str | None, api_key: str, timeout: float):
        self.provider = provider
        self.model = model
        self._client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=2)

    def complete(self, system: str, user: str, json_mode: bool = False) -> LLMResult:
        kwargs = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0 if json_mode else 0.3,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        start = time.perf_counter()
        try:
            response = self._client.chat.completions.create(**kwargs)
        except openai.OpenAIError as err:
            raise LLMError(f"{self.provider} request failed: {err}") from err
        latency_ms = int((time.perf_counter() - start) * 1000)

        text = (response.choices[0].message.content or "").strip() if response.choices else ""
        if not text:
            raise LLMError(f"{self.provider} returned an empty response")

        usage = response.usage
        result = LLMResult(
            text=text,
            provider=self.provider,
            model=self.model,
            latency_ms=latency_ms,
            prompt_tokens=getattr(usage, "prompt_tokens", None),
            completion_tokens=getattr(usage, "completion_tokens", None),
        )
        logger.info("llm_call provider=%s model=%s latency_ms=%d prompt_tokens=%s completion_tokens=%s",
                    result.provider, result.model, result.latency_ms, result.prompt_tokens, result.completion_tokens)
        return result


def build_llm(settings: Settings) -> LLMClient | None:
    """Create the configured client, or None to use template answers only."""
    if settings.llm_provider == "openai":
        if not settings.openai_api_key:
            logger.warning("LLM_PROVIDER=openai but OPENAI_API_KEY is not set; using template answers")
            return None
        return OpenAICompatibleClient("openai", settings.openai_model, None,
                                      settings.openai_api_key, settings.llm_timeout_seconds)
    if settings.llm_provider == "ollama":
        # Ollama ignores the API key, but the OpenAI client requires a non-empty value.
        return OpenAICompatibleClient("ollama", settings.ollama_model, settings.ollama_base_url,
                                      "ollama", settings.llm_timeout_seconds)
    return None
