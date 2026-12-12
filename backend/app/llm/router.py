"""Routes each request across free LLM providers with per-provider circuit breakers.

Free tiers rate-limit aggressively and change without notice, so the agent must never depend
on a single provider. A provider that returns 429 is skipped until its Retry-After passes;
one that keeps erroring is skipped for a cooldown. Fallback only happens before the first
token: once a provider has started speaking, switching mid-sentence would garble the reply.
"""

import logging
import time
from collections.abc import AsyncIterator, Callable
from typing import Any

from app.llm.base import (
    AllProvidersFailed,
    LLMProvider,
    ProviderError,
    ProviderUsed,
    RateLimited,
    StreamEvent,
)
from app.observability import LatencyMetrics, log_event

logger = logging.getLogger(__name__)


class CircuitBreaker:
    def __init__(
        self,
        failure_threshold: int = 2,
        cooldown_s: float = 30.0,
        rate_limit_cooldown_s: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.failure_threshold = failure_threshold
        self.cooldown_s = cooldown_s
        self.rate_limit_cooldown_s = rate_limit_cooldown_s
        self._clock = clock
        self._failures = 0
        self._open_until = 0.0

    def available(self) -> bool:
        return self._clock() >= self._open_until

    def record_success(self) -> None:
        self._failures = 0
        self._open_until = 0.0

    def record_failure(self) -> None:
        self._failures += 1
        if self._failures >= self.failure_threshold:
            self._open_until = self._clock() + self.cooldown_s

    def record_rate_limit(self, retry_after: float | None) -> None:
        self._open_until = self._clock() + (retry_after or self.rate_limit_cooldown_s)


class LLMRouter:
    def __init__(
        self,
        providers: list[LLMProvider],
        metrics: LatencyMetrics | None = None,
        clock: Callable[[], float] = time.monotonic,
        breaker_factory: Callable[[], CircuitBreaker] | None = None,
    ) -> None:
        if not providers:
            raise ValueError("LLMRouter needs at least one provider")
        self.providers = providers
        self.metrics = metrics or LatencyMetrics()
        self._clock = clock
        make = breaker_factory or (lambda: CircuitBreaker(clock=clock))
        self.breakers = {p.name: make() for p in providers}

    async def stream(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None
    ) -> AsyncIterator[StreamEvent]:
        errors: list[str] = []
        for provider in self.providers:
            breaker = self.breakers[provider.name]
            if not breaker.available():
                errors.append(f"{provider.name}: circuit open")
                continue

            started = False
            t0 = self._clock()
            try:
                async for event in provider.stream(messages, tools):
                    if not started:
                        started = True
                        self.metrics.observe(
                            f"llm_first_token_ms.{provider.name}", (self._clock() - t0) * 1000
                        )
                        self.metrics.incr(f"llm_requests.{provider.name}")
                        yield ProviderUsed(provider.name)
                    yield event
            except RateLimited as exc:
                breaker.record_rate_limit(exc.retry_after)
                self.metrics.incr(f"llm_rate_limited.{provider.name}")
                if started:
                    raise
                errors.append(str(exc))
                log_event(logger, "llm_fallback", logging.WARNING, provider=provider.name,
                          reason="rate_limited", retry_after=exc.retry_after)
                continue
            except ProviderError as exc:
                breaker.record_failure()
                self.metrics.incr(f"llm_errors.{provider.name}")
                if started:
                    raise
                errors.append(str(exc))
                log_event(logger, "llm_fallback", logging.WARNING, provider=provider.name,
                          reason=str(exc))
                continue

            breaker.record_success()
            return

        self.metrics.incr("llm_all_failed")
        raise AllProvidersFailed(errors)
