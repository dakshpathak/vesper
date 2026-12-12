import pytest

from app.llm import AllProvidersFailed, CircuitBreaker, LLMRouter, ProviderUsed, TextDelta
from tests.fakes import FailingLLM, ScriptedLLM, rate_limited, say


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


async def collect(router, messages=None):
    return [e async for e in router.stream(messages or [{"role": "user", "content": "hi"}])]


async def test_uses_first_healthy_provider():
    router = LLMRouter([ScriptedLLM([say("hello")], name="groq")])
    events = await collect(router)
    assert events == [ProviderUsed("groq"), TextDelta("hello")]


async def test_falls_back_on_rate_limit_and_skips_until_retry_after():
    clock = Clock()
    groq = rate_limited("groq", retry_after=30)
    backup = ScriptedLLM([say("one"), say("two"), say("three")], name="ollama")
    router = LLMRouter([groq, backup], clock=clock)

    assert (await collect(router))[0] == ProviderUsed("ollama")
    assert groq.calls == 1

    clock.t += 10  # still inside Retry-After: groq must not be called
    await collect(router)
    assert groq.calls == 1

    clock.t += 25  # Retry-After passed: groq is tried again
    await collect(router)
    assert groq.calls == 2


async def test_breaker_opens_after_repeated_errors():
    clock = Clock()
    flaky = FailingLLM("openrouter")
    backup = ScriptedLLM([say("a")] * 5, name="ollama")
    router = LLMRouter(
        [flaky, backup], clock=clock,
        breaker_factory=lambda: CircuitBreaker(failure_threshold=2, cooldown_s=30, clock=clock),
    )
    for _ in range(4):
        await collect(router)
    assert flaky.calls == 2  # opened after two failures


async def test_all_providers_failed_lists_every_reason():
    router = LLMRouter([FailingLLM("groq"), rate_limited("openrouter")])
    with pytest.raises(AllProvidersFailed) as info:
        await collect(router)
    assert len(info.value.errors) == 2


async def test_no_fallback_after_first_token():
    class DiesMidStream:
        name = "groq"

        async def stream(self, messages, tools=None):
            from app.llm import ProviderError

            yield TextDelta("half a sen")
            raise ProviderError("groq", "connection dropped")

    backup = ScriptedLLM([say("should not be used")], name="ollama")
    router = LLMRouter([DiesMidStream(), backup])
    from app.llm import ProviderError

    with pytest.raises(ProviderError):
        await collect(router)
    assert backup.requests == []
