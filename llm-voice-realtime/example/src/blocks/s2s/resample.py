"""Пересчёт аудио на стыке каскада и native-модели.

Контур живёт в 16 кГц (микрофон, VAD, распознавание), Moshi — в
24 кГц с кадрами по 1920 сэмпла (80 мс, 12,5 кадров в секунду).
Все пересчёты — линейная интерполяция: для речи этого достаточно,
и замер остаётся воспроизводимым без тяжёлых библиотек.
"""

from __future__ import annotations

import numpy as np

MOSHI_SAMPLE_RATE = 24000          # вход и выход Moshi — 24 кГц
FRAME_SAMPLES = 1920               # 1920 / 24000 = 80 мс — кадр модели
FRAME_MS = FRAME_SAMPLES / MOSHI_SAMPLE_RATE * 1000


def resample(pcm: np.ndarray, from_rate: int, to_rate: int) -> np.ndarray:
    """Линейная интерполяция int16-PCM между частотами."""
    if from_rate == to_rate:
        return pcm
    n_out = int(len(pcm) * to_rate / from_rate)
    return np.interp(
        np.linspace(0, len(pcm) - 1, n_out),
        np.arange(len(pcm)),
        pcm.astype(np.float64),
    ).astype(np.int16)


def to_frames(pcm_24k: np.ndarray) -> list[np.ndarray]:
    """Режет PCM @ 24 кГц на кадры по 1920 сэмпла; последний неполный
    кадр дополняется тишиной — модель принимает только целые кадры."""
    n = len(pcm_24k)
    frames = [pcm_24k[i:i + FRAME_SAMPLES]
              for i in range(0, n, FRAME_SAMPLES)]
    if frames and len(frames[-1]) < FRAME_SAMPLES:
        frames[-1] = np.pad(frames[-1], (0, FRAME_SAMPLES - len(frames[-1])))
    return frames
