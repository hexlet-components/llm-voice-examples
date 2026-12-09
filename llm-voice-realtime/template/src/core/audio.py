"""Аудио-обвязка контура: частоты, чтение и запись WAV.

Блоки конвейера общаются PCM-массивами: VAD и распознавание живут
в 16 кГц, синтез — в 24 кГц (частота выхода kokoro). Пересчёт — только
на стыках: вход контура (микрофон → VAD) и выход (синтез → колонки).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000          # микрофон, VAD и Whisper живут в 16 кГц
TTS_SAMPLE_RATE = 24000      # kokoro отдаёт 24 кГц
VAD_CHUNK = 512              # silero-vad для 16 кГц принимает окнами по 512 сэмплов


def read_wav(path: str | Path) -> np.ndarray:
    """WAV 16 кГц mono int16 → float32 [-1, 1]."""
    import wave
    with wave.open(str(path), "rb") as w:
        if w.getframerate() != SAMPLE_RATE or w.getnchannels() != 1:
            raise ValueError(f"нужен WAV {SAMPLE_RATE} Гц mono, в файле иначе")
        raw = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return raw.astype(np.float32) / 32768.0


def save_wav(path: str | Path, pcm: np.ndarray, sample_rate: int = TTS_SAMPLE_RATE) -> None:
    """int16 PCM → WAV-файл: 16-битные сэмплы, mono."""
    import wave
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())
