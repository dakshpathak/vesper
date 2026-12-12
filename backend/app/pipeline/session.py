"""One live call: audio in -> STT -> agent -> sentence-streamed TTS -> audio out.

Barge-in: if the caller starts talking (new audio) or the client sends `interrupt` while the
agent is speaking, the in-flight turn is cancelled at once. Only the sentences already sent
to the caller are kept in the conversation history, so the agent never "remembers" saying
something the caller never heard.
"""

import asyncio
import contextlib
import logging
import re
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from app.agent.agent import AgentText, ClinicAgent, Handoff, ModelSelected, ToolExecuted
from app.agent.prompts import GREETING, STAFF_BACK, SYSTEM_TROUBLE
from app.events import EventBus, LiveCalls
from app.llm.base import AllProvidersFailed, ProviderError
from app.observability import LatencyMetrics, log_event
from app.speech.sentences import SentenceChunker
from app.speech.stt import SpeechToText, STTError, is_probable_hallucination
from app.speech.tts import TextToSpeech

logger = logging.getLogger(__name__)

SendJson = Callable[[dict[str, Any]], Awaitable[None]]
SendBytes = Callable[[bytes], Awaitable[None]]

_MARKDOWN = re.compile(r"[*_`#>|~]+|^\s*[-•]\s+", re.MULTILINE)
# Stage directions models sometimes add: "(Waiting for user response)", "[pause]".
_STAGE = re.compile(
    r"\[[^\]]*\]|\((?=[^()]*\b(?:wait|waiting|pause|reply|response|respond|user|caller|silence|"
    r"note|end of|listening)\b)[^()]*\)", re.IGNORECASE)
_SPEAKER = re.compile(r"^\s*(?:asha|assistant|receptionist)\s*:\s*", re.IGNORECASE)


def speakable(text: str) -> str:
    """Strip markdown, stage directions and speaker labels before anything is spoken."""
    text = _SPEAKER.sub("", _STAGE.sub("", text))
    return re.sub(r"\s{2,}", " ", _MARKDOWN.sub("", text)).strip()


class UtteranceTooLarge(Exception):
    pass


class _TurnClock:
    def __init__(self, started: float, stt_ms: float | None) -> None:
        self.started = started
        self.stt_ms = stt_ms
        self.first_text_ms: float | None = None
        self.first_sentence_ms: float | None = None
        self.first_audio_ms: float | None = None

    def since_start(self) -> float:
        return (time.perf_counter() - self.started) * 1000


class CallSession:
    def __init__(
        self,
        agent: ClinicAgent,
        stt: SpeechToText,
        tts: TextToSpeech,
        metrics: LatencyMetrics,
        send_json: SendJson,
        send_bytes: SendBytes,
        *,
        clinic_name: str,
        agent_name: str,
        max_utterance_bytes: int = 10 * 1024 * 1024,
        min_utterance_bytes: int = 0,
        bus: EventBus | None = None,
        live_calls: LiveCalls | None = None,
    ) -> None:
        self.id = uuid.uuid4().hex[:12]
        self.agent = agent
        self.stt = stt
        self.tts = tts
        self.metrics = metrics
        self._send_json = send_json
        self._send_bytes = send_bytes
        self._clinic_name = clinic_name
        self._agent_name = agent_name
        self._max_bytes = max_utterance_bytes
        self._min_bytes = min_utterance_bytes
        self._bus = bus or EventBus()
        self._live = live_calls or LiveCalls()
        self.history: list[dict[str, Any]] = []
        self._audio = bytearray()
        self._turn: asyncio.Task | None = None
        self._turn_no = 0
        self.handed_off = False
        # Staff takeover: None (agent handles the call) | "waiting" | "joined"
        self.staff_state: str | None = None
        self.handoff_reason: str | None = None
        self.handoff_at: float | None = None
        self.transcript: list[dict[str, Any]] = []

    @property
    def responding(self) -> bool:
        return self._turn is not None and not self._turn.done()

    # --- lifecycle ---

    async def start(self) -> None:
        self._live.start(self.id)
        self._bus.publish({"type": "call_started", "session_id": self.id})
        await self._send_json({"type": "ready", "session_id": self.id,
                               "agent_name": self._agent_name, "clinic_name": self._clinic_name})
        text = GREETING.format(clinic_name=self._clinic_name, agent_name=self._agent_name)
        await self._send_json({"type": "turn_start", "turn": 0})
        await self._speak(text, None)
        self.history.append({"role": "assistant", "content": text})
        self._publish_line("agent", text)
        await self._send_json({"type": "state", "state": "idle"})

    async def close(self) -> None:
        if self.responding:
            assert self._turn is not None
            self._turn.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._turn
        self._live.end(self.id)
        was_queued = self.staff_state is not None
        self.staff_state = None
        self._bus.publish({"type": "call_ended", "session_id": self.id,
                           "handed_off": self.handed_off})
        if was_queued:
            self._bus.publish({"type": "staff_update", "session_id": self.id, "state": "ended"})

    # --- inbound events ---

    async def on_audio(self, chunk: bytes) -> None:
        if self.responding:
            await self.interrupt(reason="caller_speech")
        if len(self._audio) + len(chunk) > self._max_bytes:
            self._audio.clear()
            raise UtteranceTooLarge(f"utterance exceeds {self._max_bytes} bytes")
        self._audio.extend(chunk)

    async def on_end_of_utterance(self, filename: str = "utterance.wav") -> None:
        audio, self._audio = bytes(self._audio), bytearray()
        if len(audio) < max(self._min_bytes, 1):
            await self._send_json({"type": "transcript", "text": "", "dropped": "too_short"})
            await self._send_json({"type": "state", "state": "idle"})
            return
        await self._send_json({"type": "state", "state": "transcribing"})
        started = time.perf_counter()
        try:
            text = await self.stt.transcribe(audio, filename)
        except STTError as exc:
            await self._send_json({"type": "error", "code": "stt_failed", "message": str(exc)})
            await self._send_json({"type": "state", "state": "idle"})
            return
        stt_ms = (time.perf_counter() - started) * 1000
        self.metrics.observe("stt_ms", stt_ms)
        if is_probable_hallucination(text):
            self.metrics.incr("stt_dropped")
            await self._send_json({"type": "transcript", "text": "", "dropped": "noise",
                                   "heard": text})
            await self._send_json({"type": "state", "state": "idle"})
            return
        await self._send_json({"type": "transcript", "text": text})
        await self._start_turn(text, started, stt_ms)

    async def on_text(self, text: str) -> None:
        text = text.strip()[:500]
        if text:
            await self._start_turn(text, time.perf_counter(), None)

    async def interrupt(self, reason: str = "client") -> None:
        if not self.responding:
            return
        assert self._turn is not None
        self._turn.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._turn
        self.metrics.incr("barge_ins")
        await self._send_json({"type": "interrupted", "reason": reason})
        await self._send_json({"type": "state", "state": "idle"})

    async def wait_idle(self) -> None:
        if self._turn:
            with contextlib.suppress(asyncio.CancelledError):
                await self._turn

    # --- turn handling ---

    async def _start_turn(self, text: str, started: float, stt_ms: float | None) -> None:
        await self.interrupt(reason="new_turn")
        self._publish_line("caller", text)
        if self.staff_state is not None:
            # A person owns this call now: forward what the caller said, don't let the agent answer.
            self.history.append({"role": "user", "content": text})
            await self._send_json({"type": "state", "state": "idle"})
            return
        self._turn_no += 1
        self._turn = asyncio.create_task(
            self._run_turn(text, _TurnClock(started, stt_ms), self._turn_no))

    async def _run_turn(self, user_text: str, clock: _TurnClock, turn_no: int) -> None:
        spoken: list[str] = []
        chunker = SentenceChunker()
        provider = None
        await self._send_json({"type": "turn_start", "turn": turn_no})
        await self._send_json({"type": "state", "state": "thinking"})
        try:
            async for event in self.agent.respond(self.history, user_text):
                if isinstance(event, AgentText):
                    if clock.first_text_ms is None:
                        clock.first_text_ms = clock.since_start()
                    await self._send_json({"type": "agent_delta", "text": event.text})
                    for sentence in chunker.feed(event.text):
                        if await self._speak(sentence, clock):
                            spoken.append(speakable(sentence))
                elif isinstance(event, ToolExecuted):
                    await self._send_json({"type": "tool", "name": event.name,
                                           "arguments": event.arguments,
                                           "result": event.result})
                    self._bus.publish({"type": "tool", "session_id": self.id,
                                       "name": event.name, "result": event.result})
                elif isinstance(event, Handoff):
                    await self._handoff(event.reason)
                elif isinstance(event, ModelSelected):
                    provider = event.provider
            for sentence in chunker.flush():
                if await self._speak(sentence, clock):
                    spoken.append(speakable(sentence))
        except Exception as exc:
            # Never leave a caller in silence: apologise and hand off, whatever broke.
            expected = isinstance(exc, (AllProvidersFailed, ProviderError))
            logger.log(logging.ERROR, "turn_failed", exc_info=not expected,
                       extra={"fields": {"session": self.id, "error": str(exc)}})
            await self._send_json({"type": "error", "code": "llm_failed",
                                   "message": _friendly_llm_error(exc)})
            await self._speak(SYSTEM_TROUBLE, clock)
            spoken.append(SYSTEM_TROUBLE)
            await self._handoff("llm_unavailable")
        finally:
            # Runs on barge-in (CancelledError) too: keep only what the caller heard.
            if spoken:
                said = " ".join(spoken)
                self.history.append({"role": "assistant", "content": said})
                self._publish_line("agent", said)

        await self._report(clock, provider)
        await self._send_json({"type": "state", "state": "idle"})

    async def _speak(self, sentence: str, clock: _TurnClock | None) -> bool:
        text = speakable(sentence)
        if not text:
            return False
        if clock and clock.first_sentence_ms is None:
            clock.first_sentence_ms = clock.since_start()
        await self._send_json({"type": "agent_text", "text": text})
        audio = await self.tts.synthesize(text)
        if audio:
            await self._send_json({"type": "audio", "format": self.tts.format,
                                   "sample_rate": self.tts.sample_rate, "bytes": len(audio)})
            await self._send_bytes(audio)
            if clock and clock.first_audio_ms is None:
                clock.first_audio_ms = clock.since_start()
        return True

    async def _handoff(self, reason: str) -> None:
        if self.staff_state is not None:
            return
        self.handed_off = True
        self.staff_state = "waiting"
        self.handoff_reason = reason
        self.handoff_at = time.time()
        self.metrics.incr("handoffs")
        await self._send_json({"type": "handoff", "reason": reason})
        self._bus.publish({"type": "handoff", "session_id": self.id, "reason": reason})
        self._bus.publish({"type": "staff_update", "session_id": self.id, "state": "waiting"})

    # --- staff takeover ---

    async def staff_join(self) -> bool:
        if self.staff_state is None:
            return False
        await self.interrupt(reason="staff_joined")
        self.staff_state = "joined"
        await self._send_json({"type": "staff_joined"})
        self._publish_line("system", "Clinic staff joined the call")
        self._bus.publish({"type": "staff_update", "session_id": self.id, "state": "joined"})
        return True

    async def staff_say(self, text: str) -> bool:
        text = speakable(text)[:500]
        if self.staff_state != "joined" or not text:
            return False
        await self._send_json({"type": "staff_text", "text": text})
        audio = await self.tts.synthesize(text)
        if audio:
            await self._send_json({"type": "audio", "format": self.tts.format,
                                   "sample_rate": self.tts.sample_rate, "bytes": len(audio)})
            await self._send_bytes(audio)
        self.history.append({"role": "assistant", "content": text})
        self._publish_line("staff", text)
        return True

    async def staff_release(self) -> bool:
        """Give the call back to the agent."""
        if self.staff_state is None:
            return False
        self.staff_state = None
        self.handoff_reason = None
        await self._send_json({"type": "staff_left"})
        self._bus.publish({"type": "staff_update", "session_id": self.id, "state": "released"})
        text = STAFF_BACK.format(agent_name=self._agent_name)
        await self._send_json({"type": "turn_start", "turn": self._turn_no})
        await self._speak(text, None)
        self.history.append({"role": "assistant", "content": text})
        self._publish_line("agent", text)
        await self._send_json({"type": "state", "state": "idle"})
        return True

    def _publish_line(self, speaker: str, text: str) -> None:
        self.transcript.append({"speaker": speaker, "text": text, "ts": round(time.time(), 3)})
        del self.transcript[:-200]
        self._live.update(self.id, f"{speaker}: {text}")
        self._bus.publish({"type": "transcript", "session_id": self.id,
                           "speaker": speaker, "text": text})

    async def _report(self, clock: _TurnClock, provider: str | None) -> None:
        total = clock.since_start()
        report = {
            "type": "turn_metrics",
            "provider": provider,
            "stt_ms": clock.stt_ms,
            "first_text_ms": clock.first_text_ms,
            "first_sentence_ms": clock.first_sentence_ms,
            "first_audio_ms": clock.first_audio_ms,
            "total_ms": total,
        }
        for key in ("first_text_ms", "first_sentence_ms", "first_audio_ms"):
            if report[key] is not None:
                self.metrics.observe(key, report[key])
        self.metrics.observe("turn_total_ms", total)
        self.metrics.incr("turns")
        rounded = {k: (round(v, 1) if isinstance(v, float) else v) for k, v in report.items()}
        await self._send_json(rounded)
        self._bus.publish({**rounded, "session_id": self.id})
        log_event(logger, "turn_complete", session=self.id,
                  **{k: v for k, v in rounded.items() if k != "type"})


def _friendly_llm_error(exc: Exception) -> str:
    text = str(exc)
    if "401" in text or "invalid_api_key" in text.lower():
        return "The LLM provider rejected the API key. Check backend/.env."
    if "model_not_found" in text or "does not exist" in text:
        return "The configured model was not found. Check GROQ_MODEL in backend/.env."
    if isinstance(exc, AllProvidersFailed):
        return "Every LLM provider failed: " + " | ".join(e[:160] for e in exc.errors)
    return text[:300]
