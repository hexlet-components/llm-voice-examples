"""Домен «native-модель»: Moshi и её скриптовый дубль на одном контракте.

Сборка из окружения: MOSHI_FAKE=1 (по умолчанию) — FakeMoshi, smoke и
часть замеров работают без весов и без Apple Silicon; MOSHI_FAKE=0 —
живая MoshiVoice (mlx, веса качаются при первом запуске).
"""

from __future__ import annotations

from src.blocks.s2s.fake import FakeMoshi, FakeScript
from src.blocks.s2s.moshi import MoshiVoice
from src.blocks.s2s.resample import (
    FRAME_MS,
    FRAME_SAMPLES,
    MOSHI_SAMPLE_RATE,
    resample,
    to_frames,
)
from src.core.config import env, load_env


def build_moshi():
    """FakeMoshi или MoshiVoice — по переменной MOSHI_FAKE."""
    load_env()
    if env("MOSHI_FAKE", "1") == "1":
        return FakeMoshi()
    return MoshiVoice(quant=env("MOSHI_QUANT", "q4"),
                      temp=float(env("MOSHI_TEMP", "0.8")))
