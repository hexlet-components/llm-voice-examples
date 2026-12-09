#!/usr/bin/env python3
"""Аннотирует fixtures/manifest.json концом речи — speech_end_ms.

Конец речи — ноль шкалы замера: каскад и native сравниваются от одной
точки («пользователь договорил»), иначе дифф фиктивный. Аннотация
честная, не «на глаз»: silero-vad по кадрам 32 мс, последний кадр с
вероятностью речи ≥ порога и есть конец речи; в manifest пишется мс
от начала файла.

  python -m src.tools.annotate_fixtures
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.core.audio import SAMPLE_RATE, read_wav

VAD_THRESHOLD = 0.5      # тот же порог, что у каскадного VAD
CHUNK = 512              # кадр silero: 512 сэмплов @ 16 кГц = 32 мс


def speech_end_ms(audio: np.ndarray, threshold: float = VAD_THRESHOLD) -> float:
    """Мс от начала файла до последнего кадра с речью (по silero-vad)."""
    import torch
    from silero_vad import load_silero_vad

    model = load_silero_vad()
    end_ms = 0.0
    for i in range(0, len(audio) - CHUNK + 1, CHUNK):
        chunk = audio[i:i + CHUNK]
        with torch.no_grad():
            prob = float(model(torch.from_numpy(chunk), SAMPLE_RATE))
        if prob >= threshold:
            end_ms = (i + CHUNK) / SAMPLE_RATE * 1000
    return round(end_ms, 1)


def main() -> None:
    """TODO(шаг 1): конец речи в manifest — ноль шкалы обеих сторон замера.

    1. для каждой фразы прочитайте fixtures/<id>.wav;
    2. прогоните silero-vad по кадрам 32 мс и найдите последний кадр
       с вероятностью речи >= порога;
    3. переведите номер кадра в миллисекунды от начала файла;
    4. запишите speech_end_ms в manifest.json (id фразы -> мс).

    Пока не заполнено — manifest остаётся без speech_end_ms: замер
    native-модели считает нулём шкалы конец файла и помечает прогоны
    approx_zero, а smoke горит красным ровно на этой проверке.
    """
    raise NotImplementedError("TODO(шаг 1): annotate_fixtures.main")
