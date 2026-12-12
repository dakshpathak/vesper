"""Builds every dependency from Settings in one place, so tests can swap any piece."""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, time
from zoneinfo import ZoneInfo

import httpx

from app.agent.agent import ClinicAgent
from app.agent.tools import ClinicTools
from app.config import Settings
from app.domain.clinic import ClinicHours, ClinicRepository
from app.events import EventBus, LiveCalls
from app.knowledge.factory import build_retriever
from app.knowledge.retriever import HybridRetriever
from app.llm.base import LLMProvider
from app.llm.openai_compat import OpenAICompatProvider
from app.llm.router import LLMRouter
from app.observability import LatencyMetrics
from app.speech.stt import GroqWhisperSTT, SpeechToText
from app.speech.tts import NullTTS, ParlerTTS, TextToSpeech
from app.staff import StaffDesk


@dataclass
class Container:
    settings: Settings
    metrics: LatencyMetrics
    repo: ClinicRepository
    agent: ClinicAgent
    stt: SpeechToText
    tts: TextToSpeech
    llm: LLMRouter
    now: Callable[[], datetime]
    bus: EventBus = field(default_factory=EventBus)
    live_calls: LiveCalls = field(default_factory=LiveCalls)
    http: httpx.AsyncClient | None = None
    desk: StaffDesk = field(default_factory=StaffDesk)
    knowledge: HybridRetriever | None = None

    async def aclose(self) -> None:
        if self.http:
            await self.http.aclose()


def _hm(value: str) -> time:
    return time.fromisoformat(value)


def clinic_clock(timezone: str) -> Callable[[], datetime]:
    tz = ZoneInfo(timezone)

    def now() -> datetime:
        # Naive local time: the whole clinic schedule lives in one time zone.
        return datetime.now(tz).replace(tzinfo=None, microsecond=0)

    return now


def build_providers(settings: Settings, http: httpx.AsyncClient) -> list[LLMProvider]:
    available: dict[str, list[LLMProvider]] = {}
    common = {"timeout_s": settings.llm_timeout_s, "temperature": settings.llm_temperature,
              "client": http}
    if settings.groq_api_key:
        models = [settings.groq_model] + [
            m for m in settings.groq_fallback_models if m != settings.groq_model]
        groq: list[LLMProvider] = []
        for i, model in enumerate(dict.fromkeys(models)):
            # reasoning_effort is only accepted by reasoning models (gpt-oss family).
            extra = ({"reasoning_effort": settings.groq_reasoning_effort or "low"}
                     if "gpt-oss" in model else None)
            groq.append(OpenAICompatProvider(
                "groq" if i == 0 else f"groq:{model.split('/')[-1]}", settings.groq_base_url,
                model, settings.groq_api_key, extra_body=extra, **common))
        available["groq"] = groq
    if settings.openrouter_api_key:
        available["openrouter"] = [OpenAICompatProvider(
            "openrouter", settings.openrouter_base_url, settings.openrouter_model,
            settings.openrouter_api_key, extra_headers={"X-Title": "Vesper"}, **common)]
    if settings.ollama_enabled:
        available["ollama"] = [OpenAICompatProvider(
            "ollama", settings.ollama_base_url, settings.ollama_model, None, **common)]
    providers = [p for name in settings.llm_provider_order for p in available.get(name, [])]
    if not providers:
        raise RuntimeError(
            "No LLM provider configured. Set GROQ_API_KEY or OPENROUTER_API_KEY, "
            "or run Ollama locally."
        )
    return providers


def build_container(settings: Settings) -> Container:
    now = clinic_clock(settings.timezone)
    metrics = LatencyMetrics()
    bus = EventBus()
    http = httpx.AsyncClient(limits=httpx.Limits(max_connections=50))
    hours = ClinicHours(_hm(settings.clinic_open), _hm(settings.clinic_close),
                        settings.slot_minutes)
    repo = ClinicRepository(settings.database_path, hours)
    repo.seed_demo_doctors()
    llm = LLMRouter(build_providers(settings, http), metrics)
    knowledge = build_retriever(settings)
    tools = ClinicTools(repo, now, settings.booking_horizon_days, publish=bus.publish,
                        knowledge=knowledge)
    agent = ClinicAgent(
        llm, tools, agent_name=settings.agent_name, clinic_name=settings.clinic_name,
        open_hm=settings.clinic_open, close_hm=settings.clinic_close, now_fn=now,
    )
    # Names in the prompt help Whisper spell them correctly ("Kavya Iyer", not "Cavier").
    names = ", ".join(d.name for d in repo.list_doctors())
    stt = GroqWhisperSTT(settings.groq_api_key, settings.stt_model, settings.groq_base_url,
                         f"{settings.stt_prompt} Doctors: {names}.", settings.stt_language, http)
    tts: TextToSpeech = (
        ParlerTTS(settings.parler_model, settings.parler_voice)
        if settings.tts_provider == "parler" else NullTTS()
    )
    return Container(settings, metrics, repo, agent, stt, tts, llm, now, bus, LiveCalls(), http,
                     knowledge=knowledge)
