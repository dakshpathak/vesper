"""Speech-to-text. Default: Whisper large-v3-turbo on Groq's free tier."""

import unicodedata
from typing import Protocol

import httpx


class STTError(Exception):
    pass


class SpeechToText(Protocol):
    async def transcribe(self, audio: bytes, filename: str = "utterance.wav") -> str: ...


# Whisper invents these on silence, breathing or background noise (it learned them from
# video subtitles). A turn made only of one of these is dropped instead of answered.
_HALLUCINATIONS = {
    "thank you", "thanks", "thank you very much", "thanks for watching",
    "thank you for watching", "you", "bye", "okay", "ok", "so", "hmm", "uh",
    "please subscribe", "subtitles by the amaraorg community", "amaraorg",
}
_HALLUCINATION_MARKERS = ("subscribe", "like and share", "amara.org", "subtitles by")


def _normalize(text: str) -> str:
    # Drop punctuation and symbols, keep letters and digits.
    kept = "".join(ch for ch in text.lower() if unicodedata.category(ch)[0] not in "PS")
    return " ".join(kept.split())


def is_probable_hallucination(text: str) -> bool:
    norm = _normalize(text)
    if not norm:
        return True
    if norm in _HALLUCINATIONS:
        return True
    return any(marker in text.lower() for marker in _HALLUCINATION_MARKERS)


class GroqWhisperSTT:
    def __init__(
        self,
        api_key: str | None,
        model: str = "whisper-large-v3-turbo",
        base_url: str = "https://api.groq.com/openai/v1",
        prompt: str | None = None,
        language: str | None = "en",
        client: httpx.AsyncClient | None = None,
        timeout_s: float = 15.0,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._url = base_url.rstrip("/") + "/audio/transcriptions"
        self._prompt = prompt
        self._language = language
        self._client = client or httpx.AsyncClient()
        self._timeout = timeout_s

    async def transcribe(self, audio: bytes, filename: str = "utterance.wav") -> str:
        if not self._api_key:
            raise STTError("GROQ_API_KEY is not set, so voice input is off. Typing still works.")
        data = {"model": self._model, "response_format": "json", "temperature": "0"}
        if self._prompt:
            data["prompt"] = self._prompt
        if self._language:
            data["language"] = self._language
        try:
            resp = await self._client.post(
                self._url,
                headers={"Authorization": f"Bearer {self._api_key}"},
                data=data,
                files={"file": (filename, audio)},
                timeout=self._timeout,
            )
        except httpx.HTTPError as exc:
            raise STTError(f"Could not reach the speech service: {exc!r}") from exc
        if resp.status_code == 401:
            raise STTError("Groq rejected the API key. Check GROQ_API_KEY in backend/.env.")
        if resp.status_code == 429:
            raise STTError("Speech service rate limit hit. Wait a few seconds and try again.")
        if resp.status_code >= 400:
            raise STTError(f"Transcription failed: HTTP {resp.status_code} {resp.text[:200]}")
        return (resp.json().get("text") or "").strip()
