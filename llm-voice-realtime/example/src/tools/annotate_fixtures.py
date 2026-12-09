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

import argparse
import json
from pathlib import Path

import numpy as np

from src.core.audio import SAMPLE_RATE, read_wav

VAD_THRESHOLD = 0.5  # тот же порог, что у каскадного VAD
CHUNK = 512  # кадр silero: 512 сэмплов @ 16 кГц = 32 мс


def speech_end_ms(audio: np.ndarray, threshold: float = VAD_THRESHOLD) -> float:
    """Мс от начала файла до последнего кадра с речью (по silero-vad)."""
    import torch
    from silero_vad import load_silero_vad

    model = load_silero_vad()
    end_ms = 0.0
    for i in range(0, len(audio) - CHUNK + 1, CHUNK):
        chunk = audio[i : i + CHUNK]
        with torch.no_grad():
            prob = float(model(torch.from_numpy(chunk), SAMPLE_RATE))
        if prob >= threshold:
            end_ms = (i + CHUNK) / SAMPLE_RATE * 1000
    return round(end_ms, 1)


def main() -> None:
    """Шаг 1: конец речи в manifest — ноль шкалы обеих сторон замера.

    Для каждой фразы читаем fixtures/<id>.wav, находим последний кадр
    с речью и пишем speech_end_ms (мс от начала файла) прямо в запись
    фразы в manifest.json. Повторный запуск перезаписывает значения.
    """
    parser = argparse.ArgumentParser(description="конец речи фикстур -> manifest")
    parser.add_argument("--fixtures", default="fixtures")
    args = parser.parse_args()

    fixtures = Path(args.fixtures)
    manifest_path = fixtures / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    for phrase in manifest["phrases"]:
        audio = read_wav(fixtures / f"{phrase['id']}.wav")
        end_ms = speech_end_ms(audio)
        file_ms = len(audio) / SAMPLE_RATE * 1000
        phrase["speech_end_ms"] = end_ms
        print(
            f"{phrase['id']}: конец речи {end_ms:.0f} мс, файл {file_ms:.0f} мс, "
            f"тишина в хвосте {file_ms - end_ms:.0f} мс"
        )

    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nзаписано: {manifest_path}")


if __name__ == "__main__":
    main()
