import re
from datetime import time
from functools import lru_cache
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All runtime configuration, read from environment variables or a .env file."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- Clinic ---
    clinic_name: str = "Riverside Clinic"
    agent_name: str = "Ava"
    timezone: str = "Asia/Kolkata"
    clinic_open: str = "10:00"
    clinic_close: str = "17:00"
    slot_minutes: int = 30
    booking_horizon_days: int = 30
    database_path: str = "data/vesper.db"

    # --- LLM providers (all OpenAI-compatible), tried in this order ---
    llm_provider_order: list[str] = Field(default_factory=lambda: ["groq", "openrouter", "ollama"])

    groq_api_key: str | None = None
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_model: str = "llama-3.3-70b-versatile"
    # Each Groq model has its own free-tier limit, so these are tried next when one is used up.
    groq_fallback_models: list[str] = Field(
        default_factory=lambda: ["llama-3.3-70b-versatile", "openai/gpt-oss-20b",
                                 "llama-3.1-8b-instant"])

    openrouter_api_key: str | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_model: str = "meta-llama/llama-3.3-70b-instruct:free"

    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_model: str = "qwen2.5:7b"
    ollama_enabled: bool = True

    llm_timeout_s: float = 20.0
    llm_temperature: float = 0.3
    # Only for reasoning models such as openai/gpt-oss-120b on Groq: "low" keeps replies fast.
    groq_reasoning_effort: Literal["low", "medium", "high"] | None = None

    # --- Speech ---
    stt_model: str = "whisper-large-v3-turbo"
    # A language hint makes Whisper faster and stops it guessing the wrong language.
    stt_language: str | None = "en"
    stt_prompt: str = "Phone call with a clinic receptionist about doctor appointments."
    min_utterance_bytes: int = 6000
    tts_provider: Literal["none", "parler"] = "none"
    parler_model: str = "parler-tts/parler-tts-mini-v1"
    parler_voice: str = (
        "Laura speaks in a clear, warm and friendly voice at a moderate pace, "
        "with very clear audio and no background noise."
    )
    max_utterance_bytes: int = 10 * 1024 * 1024

    # --- Knowledge base (RAG) ---
    rag_enabled: bool = True
    rag_knowledge_dir: str = "knowledge"
    rag_embedder: Literal["fastembed", "ollama", "hashing"] = "fastembed"
    rag_embedding_model: str = "BAAI/bge-small-en-v1.5"
    rag_ollama_embedding_model: str = "nomic-embed-text"
    rag_vector_store: Literal["chroma", "memory"] = "chroma"
    rag_chroma_path: str = "data/chroma"
    rag_model_cache: str | None = "data/models"
    rag_rerank: bool = True
    rag_rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    rag_candidates: int = 12
    rag_top_k: int = 3
    # Chosen from the measured sweep (`python -m app.knowledge.evaluate --sweep`): a passage
    # passes if the cross-encoder OR the BGE cosine similarity vouches for it.
    rag_min_similarity: float = 0.62
    rag_min_rerank_score: float = 0.01

    # --- API ---
    admin_api_key: str | None = None
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])
    log_level: str = "INFO"
    log_file: str | None = "data/vesper.log"

    # A typo in .env should stop the server at startup with a clear message, not hang it
    # (slot_minutes=0 loops forever) or quietly offer callers no slots (close before open).
    @field_validator("timezone")
    @classmethod
    def _known_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError):
            raise ValueError(
                f"unknown time zone {value!r}; use an IANA name like Asia/Kolkata") from None
        return value

    @field_validator("clinic_open", "clinic_close")
    @classmethod
    def _hh_mm(cls, value: str) -> str:
        # fromisoformat alone also takes "10", "10.30" and "10:00:00+05:30".
        try:
            if not re.fullmatch(r"\d{2}:\d{2}", value):
                raise ValueError
            time.fromisoformat(value)
        except ValueError:
            raise ValueError(
                f"{value!r} is not a time; use 24-hour HH:MM such as 09:30") from None
        return value

    @field_validator("slot_minutes", "booking_horizon_days")
    @classmethod
    def _positive(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("must be greater than 0")
        return value

    @model_validator(mode="after")
    def _hours_fit_a_slot(self) -> "Settings":
        opens, closes = time.fromisoformat(self.clinic_open), time.fromisoformat(self.clinic_close)
        minutes = (closes.hour * 60 + closes.minute) - (opens.hour * 60 + opens.minute)
        if minutes <= 0:
            raise ValueError(
                f"clinic_close ({self.clinic_close}) must be after "
                f"clinic_open ({self.clinic_open})")
        if minutes < self.slot_minutes:
            raise ValueError(
                f"opening hours ({self.clinic_open}-{self.clinic_close}) are shorter than "
                f"one {self.slot_minutes}-minute slot")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
