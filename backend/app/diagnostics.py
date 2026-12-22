"""One-click system check: is each model reachable, does it support tool calling,
is the speech-to-text key valid? Turns "it doesn't answer" into a specific reason."""

import asyncio
import time
from typing import Any

import httpx

from app.container import Container
from app.llm.base import LLMProvider, ProviderError, TextDelta, ToolCallsReady

_TOOL_PROBE = [{
    "type": "function",
    "function": {
        "name": "list_doctors",
        "description": "List the clinic's doctors.",
        "parameters": {"type": "object", "properties": {}},
    },
}]


def _explain(provider: str, exc: Exception) -> str:
    # asyncio.timeout() raises a bare TimeoutError whose str() is "", so check the type
    # first; otherwise a slow provider shows up in the check with a blank reason.
    if isinstance(exc, TimeoutError | httpx.TimeoutException):
        return "Timed out. The provider is slow or unreachable from this network."
    text = str(exc)
    # Trust the HTTP status when the provider gave one, so a "404" or "401" that only
    # appears inside an error body or request id isn't mistaken for the real cause.
    status = getattr(exc, "status", None)
    if status in (401, 403) or (status is None and (
            "401" in text or "invalid_api_key" in text.lower())):
        return "API key rejected. Check the key in backend/.env."
    if ("model_not_found" in text or "does not exist" in text or status == 404
            or (status is None and "404" in text)):
        return "Model not found. Check the model name in backend/.env."
    if status == 429 or "rate limited" in text or (status is None and "429" in text):
        return "Rate limited (free tier used up for now). Wait a minute or switch model."
    if provider == "ollama" and ("ConnectError" in text or "refused" in text.lower()):
        return "Ollama isn't running. Start the Ollama app, or set OLLAMA_ENABLED=false."
    if "timeout" in text.lower():
        return "Timed out. The provider is slow or unreachable from this network."
    return text[:240] or f"{type(exc).__name__} (no details)"


async def _check_provider(provider: LLMProvider, timeout_s: float) -> dict[str, Any]:
    result: dict[str, Any] = {"name": provider.name, "model": getattr(provider, "model", "")}
    started = time.perf_counter()
    try:
        async with asyncio.timeout(timeout_s):
            text = ""
            async for event in provider.stream(
                [{"role": "user", "content": "Reply with the single word: ok"}]
            ):
                if isinstance(event, TextDelta):
                    text += event.text
        ms = round((time.perf_counter() - started) * 1000)
        result["chat"] = {"ok": bool(text.strip()), "ms": ms,
                          "detail": "replied" if text.strip() else "empty reply"}
    except (ProviderError, TimeoutError, httpx.HTTPError) as exc:
        result["chat"] = {"ok": False, "detail": _explain(provider.name, exc)}
        result["ok"] = False
        return result

    started = time.perf_counter()
    try:
        async with asyncio.timeout(timeout_s):
            called = False
            async for event in provider.stream(
                [{"role": "system", "content": "You are a clinic receptionist. Use tools."},
                 {"role": "user", "content": "Which doctors work at the clinic?"}],
                _TOOL_PROBE,
            ):
                if isinstance(event, ToolCallsReady):
                    called = True
        result["tools"] = {
            "ok": called, "ms": round((time.perf_counter() - started) * 1000),
            "detail": "calls tools" if called else
            "answered without calling a tool; bookings will be unreliable with this model",
        }
    except (ProviderError, TimeoutError, httpx.HTTPError) as exc:
        result["tools"] = {"ok": False, "detail": _explain(provider.name, exc)}
    result["ok"] = result["chat"]["ok"] and result["tools"]["ok"]
    return result


async def _check_stt(container: Container, timeout_s: float) -> dict[str, Any]:
    settings = container.settings
    if not settings.groq_api_key:
        return {"ok": False, "detail": "GROQ_API_KEY not set: voice input is off (typing works)."}
    client = container.http or httpx.AsyncClient()
    try:
        resp = await client.get(
            settings.groq_base_url.rstrip("/") + "/models",
            headers={"Authorization": f"Bearer {settings.groq_api_key}"}, timeout=timeout_s,
        )
    except httpx.HTTPError as exc:
        return {"ok": False, "detail": f"Can't reach Groq: {exc!r}"[:240]}
    if resp.status_code == 401:
        return {"ok": False, "detail": "Groq API key rejected."}
    if resp.status_code >= 400:
        return {"ok": False, "detail": f"Groq returned HTTP {resp.status_code}."}
    models = {m.get("id") for m in resp.json().get("data", [])}
    if settings.stt_model not in models:
        return {"ok": False, "detail": f"Speech model {settings.stt_model} isn't available."}
    return {"ok": True, "detail": f"key valid, {settings.stt_model} available"}


async def run_diagnostics(container: Container, timeout_s: float = 15.0) -> dict[str, Any]:
    llm_checks = [_check_provider(p, timeout_s) for p in container.llm.providers]
    results = await asyncio.gather(*llm_checks, _check_stt(container, timeout_s))
    providers, stt = list(results[:-1]), results[-1]
    usable = [p["name"] for p in providers if p.get("chat", {}).get("ok")]
    return {
        "ok": bool(usable),
        "summary": (f"Calls will use {usable[0]}." if usable else
                    "No model is reachable, so the agent can't answer. See details."),
        "providers": providers,
        "speech_to_text": stt,
    }
