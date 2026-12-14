"""GroqWhisperSTT: the request it sends and how each failure becomes a readable STTError."""

import httpx
import pytest

from app.speech.stt import GroqWhisperSTT, STTError


def make_stt(handler, **kwargs) -> GroqWhisperSTT:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return GroqWhisperSTT(api_key=kwargs.pop("api_key", "gsk-test"), client=client, **kwargs)


async def test_sends_model_prompt_language_and_audio():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["Authorization"]
        seen["body"] = request.read()
        return httpx.Response(200, json={"text": "  Is Dr. Mehta free tomorrow?  "})

    stt = make_stt(handler, prompt="Dr. Mehta, Dr. Iyer", base_url="https://stt.example/v1/")
    text = await stt.transcribe(b"RIFF-fake-wav", filename="turn.wav")

    assert text == "Is Dr. Mehta free tomorrow?"
    assert seen["url"] == "https://stt.example/v1/audio/transcriptions"
    assert seen["auth"] == "Bearer gsk-test"
    body = seen["body"]
    for part in (b"whisper-large-v3-turbo", b"Dr. Mehta, Dr. Iyer", b'name="language"',
                 b'filename="turn.wav"', b"RIFF-fake-wav"):
        assert part in body


async def test_language_and_prompt_are_optional():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = request.read()
        return httpx.Response(200, json={"text": "hello"})

    await make_stt(handler, language=None).transcribe(b"wav")
    assert b'name="language"' not in seen["body"]
    assert b'name="prompt"' not in seen["body"]


async def test_missing_text_field_returns_empty_string():
    stt = make_stt(lambda request: httpx.Response(200, json={"text": None}))
    assert await stt.transcribe(b"wav") == ""


async def test_missing_api_key_fails_without_a_request():
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request should be made without a key")

    with pytest.raises(STTError, match="GROQ_API_KEY is not set"):
        await make_stt(handler, api_key=None).transcribe(b"wav")


@pytest.mark.parametrize(("status", "message"), [
    (401, "rejected the API key"),
    (429, "rate limit"),
    (500, "HTTP 500"),
])
async def test_http_errors_become_readable_stt_errors(status, message):
    stt = make_stt(lambda request: httpx.Response(status, text="upstream says no"))
    with pytest.raises(STTError, match=message):
        await stt.transcribe(b"wav")


async def test_network_failure_becomes_stt_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with pytest.raises(STTError, match="Could not reach the speech service"):
        await make_stt(handler).transcribe(b"wav")
