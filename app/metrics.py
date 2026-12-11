"""Minimal in-process metrics, exposed at GET /metrics.

Enough for a proof of concept. In production these would be Prometheus counters and
histograms (or OpenTelemetry metrics) scraped by the monitoring stack.
"""

import threading
from collections import Counter


class Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests = 0
        self.intents: Counter[str] = Counter()
        self.parsers: Counter[str] = Counter()
        self.llm_calls = 0
        self.llm_fallbacks = 0
        self.no_results = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.estimated_cost_usd = 0.0
        self._latencies_ms: list[int] = []

    def record(self, intent: str, parser: str, movies_found: int, latency_ms: int,
               llm_called: bool, llm_fallback: bool, prompt_tokens: int | None, completion_tokens: int | None,
               estimated_cost_usd: float | None = None) -> None:
        with self._lock:
            self.requests += 1
            self.intents[intent] += 1
            self.parsers[parser] += 1
            self.llm_calls += int(llm_called)
            self.llm_fallbacks += int(llm_fallback)
            self.no_results += int(movies_found == 0 and intent in ("recommend", "similar", "movie_info"))
            self.prompt_tokens += prompt_tokens or 0
            self.completion_tokens += completion_tokens or 0
            self.estimated_cost_usd += estimated_cost_usd or 0.0
            self._latencies_ms = (self._latencies_ms + [latency_ms])[-1000:]  # keep the last 1,000

    def snapshot(self) -> dict:
        with self._lock:
            latencies = sorted(self._latencies_ms)

            def pct(p: float) -> int | None:
                return latencies[min(len(latencies) - 1, int(p * len(latencies)))] if latencies else None

            return {
                "requests": self.requests,
                "intents": dict(self.intents),
                "parsers": dict(self.parsers),
                "llm_calls": self.llm_calls,
                "llm_fallbacks": self.llm_fallbacks,
                "no_result_queries": self.no_results,
                "tokens": {"prompt": self.prompt_tokens, "completion": self.completion_tokens,
                           "total": self.prompt_tokens + self.completion_tokens},
                "estimated_cost_usd": round(self.estimated_cost_usd, 6),
                "latency_ms": {"p50": pct(0.5), "p95": pct(0.95)},
            }