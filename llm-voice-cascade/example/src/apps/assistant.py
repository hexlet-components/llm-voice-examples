#!/usr/bin/env python3
"""CLI голосового контура: файл-режим без микрофона, живой режим с ним.

  python -m src.apps.assistant --file fixtures/phrase_1.wav              # ход + бюджет фаз
  python -m src.apps.assistant --file fixtures/phrase_1.wav --no-overlap # наивный контур
  python -m src.apps.assistant --mic                                     # живой ход

Файл-режим мерит весь конвейер (VAD → распознавание → LLM → синтез)
на любой машине, микрофон не нужен. Живой режим — тот же конвейер плюс
ввод и вывод аудио.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from src.core.assembly import build_components
from src.core.audio import SAMPLE_RATE, TTS_SAMPLE_RATE, read_wav, save_wav
from src.core.config import env
from src.core.pipeline import run_turn, turn_from_utterance


def turn_from_file(path: str, overlap: bool, out_dir: str = "out") -> None:
    vad, asr, llm, tts = build_components()
    audio = read_wav(path)
    phrase_id = Path(path).stem
    print(f"Ход по файлу {path} (overlap={overlap})...")
    run = run_turn(vad, asr, llm, tts, phrase_id, audio, overlap=overlap)
    print(run.table())
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    answer_path = out / f"answer_{phrase_id}.wav"
    if run.answer_pcm is not None:
        save_wav(answer_path, run.answer_pcm)
        print(f"  ответ голосом: {answer_path}")
        print(f"  ответ текстом: «{run.text_out}»")


def turn_live() -> None:
    """Живой ход: микрофон → конвейер → колонки, по кругу.

    Тот же конвейер, что и в файл-режиме: VAD собирает фразу из потока,
    дальше — turn_from_utterance. Overlap синтеза с генерацией LLM внутри;
    воспроизведение — после сборки ответа (упрощение живого режима).
    """
    import queue as queue_mod

    import sounddevice as sd

    vad, asr, llm, tts = build_components()
    if llm is None:
        sys.exit("LLM_BASE_URL не задан: живой ход без сервера модели не имеет смысла")

    print("Живой режим. Говорите после подсказки; Ctrl+C — выход.")
    print(f"VAD: пауза тишины {vad.silence_ms} мс закрывает фразу")
    try:
        while True:
            vad.reset()
            utterance: np.ndarray | None = None
            print("\n🎤 говорите...")
            raw_q: queue_mod.Queue = queue_mod.Queue()

            def mic_callback(indata, frames, time_info, status):
                raw_q.put(bytes(indata))

            with sd.RawInputStream(samplerate=SAMPLE_RATE, blocksize=512,
                                   dtype="int16", channels=1,
                                   callback=mic_callback):
                while utterance is None:
                    chunk = np.frombuffer(raw_q.get(), dtype=np.int16)
                    utterance = vad.push(chunk.astype(np.float32) / 32768.0)
            print("🎙 фраза собрана")

            run = turn_from_utterance(asr, llm, tts, "live", utterance,
                                      overlap=True, vad_tail_ms=vad.silence_ms)
            print(f"📜 распознано: «{run.text_in}»")
            print(f"💬 {run.text_out}")
            if run.answer_pcm is not None:
                print("🔊 отвечаю...")
                sd.play(run.answer_pcm, samplerate=TTS_SAMPLE_RATE)
                sd.wait()
            print(run.table())
    except KeyboardInterrupt:
        print("\nвыход")


def main() -> None:
    parser = argparse.ArgumentParser(description="голосовой контур из блоков")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--file", help="WAV 16 кГц mono с фразой")
    group.add_argument("--mic", action="store_true", help="живой ход с микрофона")
    parser.add_argument("--no-overlap", action="store_true",
                        help="наивный контур: полный ответ LLM, потом весь синтез")
    args = parser.parse_args()

    if args.file:
        turn_from_file(args.file, overlap=not args.no_overlap)
    else:
        turn_live()


if __name__ == "__main__":
    main()
