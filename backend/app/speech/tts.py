"""Text-to-speech.

- `NullTTS`: text only. The client speaks the text with on-device TTS. Zero cost, zero
  server load; the default for development.
- `ParlerTTS`: Hugging Face's open Parler-TTS, run locally. Needs the extra
  packages in requirements-tts.txt and is fastest on a GPU or Apple Silicon (MPS).
"""

import asyncio
import io
import wave
from typing import Protocol


class TextToSpeech(Protocol):
    format: str
    sample_rate: int

    async def synthesize(self, text: str) -> bytes: ...


class NullTTS:
    format = "none"
    sample_rate = 0

    async def synthesize(self, text: str) -> bytes:
        return b""


def float_to_wav(samples, sample_rate: int) -> bytes:
    import numpy as np

    # Casting a NaN sample (a rare model glitch) to int16 is undefined in NumPy: the value
    # depends on the platform. Make it silence, and inf full scale, before clipping.
    samples = np.nan_to_num(np.asarray(samples, dtype=np.float32), nan=0.0, posinf=1.0, neginf=-1.0)
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm)
    return buf.getvalue()


class ParlerTTS:
    format = "wav"

    def __init__(self, model_id: str, voice_description: str) -> None:
        import torch
        from parler_tts import ParlerTTSForConditionalGeneration
        from transformers import AutoTokenizer

        if torch.cuda.is_available():
            self._device = "cuda"
        elif torch.backends.mps.is_available():
            self._device = "mps"
        else:
            self._device = "cpu"
        self._torch = torch
        self._model = ParlerTTSForConditionalGeneration.from_pretrained(model_id).to(self._device)
        self._tokenizer = AutoTokenizer.from_pretrained(model_id)
        self._desc_tokenizer = AutoTokenizer.from_pretrained(
            self._model.config.text_encoder._name_or_path
        )
        self.sample_rate = self._model.config.sampling_rate
        self._desc = self._desc_tokenizer(voice_description, return_tensors="pt").to(self._device)
        self._lock = asyncio.Lock()  # one generation at a time per model instance

    def _generate(self, text: str) -> bytes:
        prompt = self._tokenizer(text, return_tensors="pt").to(self._device)
        with self._torch.inference_mode():
            audio = self._model.generate(
                input_ids=self._desc.input_ids,
                attention_mask=self._desc.attention_mask,
                prompt_input_ids=prompt.input_ids,
                prompt_attention_mask=prompt.attention_mask,
            )
        return float_to_wav(audio.cpu().numpy().squeeze(), self.sample_rate)

    async def synthesize(self, text: str) -> bytes:
        async with self._lock:
            return await asyncio.to_thread(self._generate, text)
