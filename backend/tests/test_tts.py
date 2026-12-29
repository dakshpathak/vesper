import asyncio
import io
import wave
import warnings

import numpy as np

from app.speech.tts import NullTTS, float_to_wav


def read_wav(data: bytes):
    with wave.open(io.BytesIO(data), "rb") as wav:
        params = (wav.getnchannels(), wav.getsampwidth(), wav.getframerate())
        frames = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    return params, frames


def test_float_to_wav_writes_mono_16_bit_at_the_given_rate():
    params, frames = read_wav(float_to_wav(np.array([0.0, 0.5, -0.5, 1.0, -1.0]), 24000))
    assert params == (1, 2, 24000)
    assert frames.tolist() == [0, 16383, -16383, 32767, -32767]


def test_float_to_wav_clips_out_of_range_samples():
    _, frames = read_wav(float_to_wav(np.array([3.0, -7.5]), 16000))
    assert frames.tolist() == [32767, -32767]


def test_float_to_wav_silences_nan_and_clamps_inf():
    # Casting NaN to int16 is undefined in NumPy (platform-dependent value plus a warning), so
    # the encoder must replace it before the cast.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        data = float_to_wav(np.array([np.nan, np.inf, -np.inf, 0.25]), 16000)
    _, frames = read_wav(data)
    assert frames.tolist() == [0, 32767, -32767, 8191]


def test_float_to_wav_accepts_a_plain_list_and_empty_audio():
    _, frames = read_wav(float_to_wav([0.1, -0.1], 16000))
    assert frames.tolist() == [3276, -3276]
    _, empty = read_wav(float_to_wav(np.array([]), 16000))
    assert empty.size == 0


def test_null_tts_returns_no_audio():
    tts = NullTTS()
    assert tts.format == "none"
    assert asyncio.run(tts.synthesize("Hello")) == b""
