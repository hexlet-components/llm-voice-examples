#!/usr/bin/env python3
"""Генерирует fixtures/*.wav из manifest.json: синтезирует фразы голосом
kokoro и обкладывает тишиной (0.5 с впереди, 1.5 с сзади), чтобы VAD
жил в естественных условиях. Фикстуры коммитятся: их пересоздание —
только при смене набора фраз.

  python -m src.tools.make_fixtures
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.blocks.tts import Synth
from src.core.audio import SAMPLE_RATE, save_wav

LEAD_SILENCE_MS = 500
TAIL_SILENCE_MS = 1500


def resample_16k(pcm_24k: np.ndarray, rate_24k: int) -> np.ndarray:
    """24 кГц → 16 кГц (VAD и Whisper живут в 16 кГц). Линейная
    интерполяция: для речи этого достаточно."""
    n_out = int(len(pcm_24k) * SAMPLE_RATE / rate_24k)
    return np.interp(
        np.linspace(0, len(pcm_24k) - 1, n_out),
        np.arange(len(pcm_24k)),
        pcm_24k.astype(np.float64),
    ).astype(np.int16)


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    fixtures = root / "fixtures"
    manifest = json.loads((fixtures / "manifest.json").read_text(encoding="utf-8"))

    tts = Synth()
    for phrase in manifest["phrases"]:
        pcm_24k = tts.synth(phrase["text"])
        pcm = resample_16k(pcm_24k, tts.sample_rate)
        lead = np.zeros(int(LEAD_SILENCE_MS / 1000 * SAMPLE_RATE), dtype=np.int16)
        tail = np.zeros(int(TAIL_SILENCE_MS / 1000 * SAMPLE_RATE), dtype=np.int16)
        wav = np.concatenate([lead, pcm, tail])
        save_wav(fixtures / f"{phrase['id']}.wav", wav, sample_rate=SAMPLE_RATE)
        print(f"{phrase['id']}.wav: {len(wav) / SAMPLE_RATE:.1f} с — «{phrase['text']}»")


if __name__ == "__main__":
    main()
