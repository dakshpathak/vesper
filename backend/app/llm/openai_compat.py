"""Streaming client for any OpenAI-compatible chat API (Groq, OpenRouter, Ollama, vLLM...)."""

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from app.llm.base import (
    ProviderError,
    RateLimited,
    StreamEvent,
    TextDelta,
    ToolCall,
    ToolCallsReady,
)


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None


class OpenAICompatProvider:
    def __init__(
        self,
        name: str,
        base_url: str,
        model: str,
        api_key: str | None = None,
        *,
        timeout_s: float = 20.0,
        temperature: float = 0.3,
        client: httpx.AsyncClient | None = None,
        extra_headers: dict[str, str] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        self._extra_body = extra_body or {}
        self.name = name
        self.model = model
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._api_key = api_key
        self._timeout = httpx.Timeout(timeout_s, connect=5.0)
        self._temperature = temperature
        self._client = client or httpx.AsyncClient()
        self._extra_headers = extra_headers or {}

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", **self._extra_headers}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    async def stream(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None
    ) -> AsyncIterator[StreamEvent]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "temperature": self._temperature,
            **self._extra_body,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        try:
            async with self._client.stream(
                "POST", self._url, json=payload, headers=self._headers(), timeout=self._timeout
            ) as resp:
                if resp.status_code == 429:
                    retry_after = _parse_retry_after(resp.headers.get("retry-after"))
                    raise RateLimited(self.name, retry_after)
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", "replace")[:300]
                    raise ProviderError(
                        self.name, f"HTTP {resp.status_code}: {body}", status=resp.status_code
                    )
                async for event in self._parse_sse(resp):
                    yield event
        except httpx.TimeoutException as exc:
            raise ProviderError(self.name, f"timeout: {exc!r}") from exc
        except httpx.TransportError as exc:
            raise ProviderError(self.name, f"transport error: {exc!r}") from exc

    async def _parse_sse(self, resp: httpx.Response) -> AsyncIterator[StreamEvent]:
        # Tool calls arrive as fragments keyed by index; assemble them, emit once at the end.
        partial: dict[int, dict[str, str]] = {}
        async for line in resp.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if not data:
                continue
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError as exc:
                raise ProviderError(self.name, f"bad stream chunk: {data[:120]}") from exc
            if "error" in chunk:
                raise ProviderError(self.name, f"stream error: {chunk['error']}")
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            if delta.get("content"):
                yield TextDelta(delta["content"])
            for tc in delta.get("tool_calls") or []:
                slot = partial.setdefault(tc.get("index", 0), {"id": "", "name": "", "args": ""})
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name") and not slot["name"]:
                    slot["name"] = fn["name"]
                if fn.get("arguments"):
                    slot["args"] += fn["arguments"]
        if partial:
            yield ToolCallsReady(
                [
                    ToolCall(id=s["id"] or f"call_{i}", name=s["name"], arguments=s["args"] or "{}")
                    for i, s in sorted(partial.items())
                ]
            )
