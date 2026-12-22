import asyncio

import httpx

from app.diagnostics import _check_provider, _explain
from app.llm import ProviderError, RateLimited


def test_bare_timeout_gets_a_reason():
    # asyncio.timeout() raises TimeoutError with an empty message.
    assert str(TimeoutError()) == ""
    assert _explain("groq", TimeoutError()).startswith("Timed out")
    assert _explain("groq", httpx.ReadTimeout("")).startswith("Timed out")


def test_status_beats_numbers_inside_the_body():
    # A 500 whose body happens to contain "404" or "401" is not a missing model or bad key.
    err = ProviderError("groq", "HTTP 500: upstream error, request id req_4041x", status=500)
    assert _explain("groq", err) == "[groq] HTTP 500: upstream error, request id req_4041x"


def test_status_codes_map_to_reasons():
    assert "API key rejected" in _explain("groq", ProviderError("groq", "HTTP 401: {}", status=401))
    assert "API key rejected" in _explain("groq", ProviderError("groq", "HTTP 403: {}", status=403))
    assert "Model not found" in _explain("groq", ProviderError("groq", "HTTP 404: {}", status=404))
    assert "Model not found" in _explain(
        "groq", ProviderError("groq", 'HTTP 400: {"code":"model_not_found"}', status=400))
    assert "Rate limited" in _explain("groq", RateLimited("groq", 10))


def test_errors_without_status_still_use_the_text():
    assert "API key rejected" in _explain("x", RuntimeError("invalid_api_key"))
    assert "Ollama isn't running" in _explain(
        "ollama", ProviderError("ollama", "transport error: ConnectError('refused')"))
    assert "Timed out" in _explain("groq", ProviderError("groq", "timeout: ReadTimeout('')"))


def test_empty_message_never_gives_blank_detail():
    assert _explain("groq", ValueError()) == "ValueError (no details)"


class _Hangs:
    name = "groq"
    model = "slow-model"

    async def stream(self, messages, tools=None):
        await asyncio.sleep(10)
        yield  # pragma: no cover


def test_check_provider_reports_its_own_timeout():
    result = asyncio.run(_check_provider(_Hangs(), timeout_s=0.05))
    assert result["ok"] is False
    assert result["chat"]["detail"].startswith("Timed out")
