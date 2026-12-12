import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

from app.llm.base import (
    ProviderError,
    RateLimited,
    StreamEvent,
    TextDelta,
    ToolCall,
    ToolCallsReady,
)


def say(*parts: str) -> list[StreamEvent]:
    return [TextDelta(p) for p in parts]


def call_tool(name: str, call_id: str = "c1", **args: Any) -> list[StreamEvent]:
    return [ToolCallsReady([ToolCall(call_id, name, json.dumps(args))])]


class ScriptedLLM:
    """Plays back one scripted round per `stream` call and records what it was sent."""

    def __init__(self, rounds: list[list[StreamEvent]], name: str = "fake",
                 delay_s: float = 0.0) -> None:
        self.name = name
        self.rounds = list(rounds)
        self.delay_s = delay_s
        self.requests: list[list[dict[str, Any]]] = []

    async def stream(self, messages, tools=None) -> AsyncIterator[StreamEvent]:
        self.requests.append([dict(m) for m in messages])
        events = self.rounds.pop(0) if self.rounds else say("Sure.")
        for event in events:
            if self.delay_s:
                await asyncio.sleep(self.delay_s)
            yield event


class FailingLLM:
    def __init__(self, name: str, error: Exception | None = None) -> None:
        self.name = name
        self.error = error or ProviderError(name, "boom", status=500)
        self.calls = 0

    async def stream(self, messages, tools=None) -> AsyncIterator[StreamEvent]:
        self.calls += 1
        raise self.error
        yield  # pragma: no cover  (makes this an async generator)


def rate_limited(name: str, retry_after: float | None = None) -> FailingLLM:
    return FailingLLM(name, RateLimited(name, retry_after))


class FakeSTT:
    def __init__(self, text: str = "") -> None:
        self.text = text
        self.received: list[bytes] = []

    async def transcribe(self, audio: bytes, filename: str = "utterance.wav") -> str:
        self.received.append(audio)
        return self.text


class FakeTTS:
    format = "wav"
    sample_rate = 16000

    def __init__(self, delay_s: float = 0.0) -> None:
        self.delay_s = delay_s
        self.spoken: list[str] = []

    async def synthesize(self, text: str) -> bytes:
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        self.spoken.append(text)
        return b"RIFF" + text.encode()
