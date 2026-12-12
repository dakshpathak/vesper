import json

import httpx
import pytest

from app.llm import ProviderError, RateLimited, TextDelta, ToolCallsReady
from app.llm.openai_compat import OpenAICompatProvider


def sse(*chunks: dict) -> bytes:
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    return body.encode()


def provider(handler) -> OpenAICompatProvider:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return OpenAICompatProvider("groq", "https://example.test/v1", "m", "key", client=client)


async def test_streams_text_and_assembles_fragmented_tool_calls():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, content=sse(
            {"choices": [{"delta": {"content": "Ek second"}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_9", "function": {
                "name": "check_availability", "arguments": '{"doctor_id": '}}]}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {
                "arguments": '"dr-mehta", "date": "2026-12-15"}'}}]}}]},
        ))

    events = [e async for e in provider(handler).stream([{"role": "user", "content": "x"}],
                                                        tools=[{"type": "function"}])]
    assert seen["auth"] == "Bearer key"
    assert seen["body"]["stream"] is True and seen["body"]["tool_choice"] == "auto"
    assert events[0] == TextDelta("Ek second")
    assert isinstance(events[1], ToolCallsReady)
    call = events[1].calls[0]
    assert call.id == "call_9" and call.name == "check_availability"
    assert json.loads(call.arguments) == {"doctor_id": "dr-mehta", "date": "2026-12-15"}


async def test_429_raises_rate_limited_with_retry_after():
    p = provider(lambda r: httpx.Response(429, headers={"retry-after": "12"}))
    with pytest.raises(RateLimited) as info:
        _ = [e async for e in p.stream([])]
    assert info.value.retry_after == 12


async def test_server_error_and_network_error_raise_provider_error():
    with pytest.raises(ProviderError):
        _ = [e async for e in provider(lambda r: httpx.Response(503, text="down")).stream([])]

    def boom(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(ProviderError):
        _ = [e async for e in provider(boom).stream([])]
