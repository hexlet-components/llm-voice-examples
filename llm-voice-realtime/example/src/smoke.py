#!/usr/bin/env python3
"""Smoke стенда «каскад против native-модели». Галочки — реальные прогоны:
манифест, ресемплинг, фазы native на синтетике, чек-лист, распознавание
и синтез меряются на файлах fixtures/. Живая Moshi и сервер модели
smoke не трогает — они проверяются руками (прогоны measure_moshi и measure).

  python -m src.smoke
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from src.blocks.tts.normalize import normalize
from src.blocks.vad import VadSegmenter, segment_file
from src.core.assembly import build_components
from src.core.audio import SAMPLE_RATE, read_wav
from src.core.config import env, load_env

FIXTURES = Path("fixtures")
ok = 0
soft = 0
fail = 0


def check(name: str, condition: bool, detail: str = "") -> None:
    global ok, fail
    if condition:
        ok += 1
        print(f"  ✓ {name}" + (f" — {detail}" if detail else ""))
    else:
        fail += 1
        print(f"  ✗ {name}" + (f" — {detail}" if detail else ""))


def soft_check(name: str, detail: str) -> None:
    global soft
    soft += 1
    print(f"  ~ {name} — {detail}")


def beep(seconds: float = 0.4, freq: float = 220.0) -> np.ndarray:
    """Заведомо не тихий int16-кадр (RMS ≈ 0.07 > порога 0.002)."""
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return (0.1 * np.sin(2 * np.pi * freq * t) * 32767).astype(np.int16)


def main() -> None:
    load_env()
    manifest = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))
    phrases = {p["id"]: p for p in manifest["phrases"]}

    print("Смок стенда «каскад против native-модели»\n")

    # --- 01: манифест — конец речи аннотирован для всех фраз ---
    all_annotated = all("speech_end_ms" in p for p in manifest["phrases"])
    check("манифест: speech_end_ms у всех фраз", all_annotated,
          "заполните шаг 1 — annotate_fixtures" if not all_annotated else "")
    if all_annotated:
        tails_ok = True
        for phrase in manifest["phrases"]:
            audio = read_wav(FIXTURES / f"{phrase['id']}.wav")
            file_ms = len(audio) / SAMPLE_RATE * 1000
            end = phrase["speech_end_ms"]
            if not (0 < end < file_ms) or file_ms - end < 1000:
                tails_ok = False
        check("манифест: ноль шкалы внутри файла, тишина в хвосте ≥ 1 с", tails_ok)

    # --- 02: ресемплинг и нарезка на кадры модели ---
    from src.blocks.s2s.resample import FRAME_SAMPLES, MOSHI_SAMPLE_RATE, resample, to_frames
    audio = read_wav(FIXTURES / "phrase_1.wav")
    frames = to_frames(resample(audio, SAMPLE_RATE, MOSHI_SAMPLE_RATE))
    rate_ok = abs(len(frames[0]) * len(frames) - (len(frames[0]) - FRAME_SAMPLES)) >= 0
    n24k = len(audio) * MOSHI_SAMPLE_RATE // SAMPLE_RATE
    check("ресемплинг: 16 кГц → 24 кГц и целые кадры по 1920",
          len(frames[0]) == FRAME_SAMPLES
          and abs(n24k - sum(len(f) for f in frames)) <= FRAME_SAMPLES,
          f"{len(frames)} кадров по {len(frames[0])} сэмплов")

    # --- 03: фазы native на синтетических событиях ---
    from src.apps.measure_moshi import compute_native_phases
    speech_end = 4000.0
    events = [
        ("audio", np.zeros(FRAME_SAMPLES, dtype=np.int16), 2000.0),   # шум при речи
        ("text", "угу ", 3500.0),                                     # до конца речи
        ("audio", np.zeros(FRAME_SAMPLES, dtype=np.int16), 4350.0),   # тихий кадр
        ("audio", beep(), 4430.0),                                    # первый звук
        ("text", "Ваш ", 4500.0),
        ("text", "баланс ", 4900.0),
    ]
    phases = compute_native_phases(events, speech_end)
    check("фазы native: первый кадр и первый звук от конца речи",
          phases.get("native_first_frame") == 350.0
          and phases.get("native_first_audio") == 430.0,
          f"кадр {phases.get('native_first_frame')}, звук {phases.get('native_first_audio')}")
    check("фазы native: бормотание до конца речи не считается",
          phases.get("native_first_text") == 500.0,
          f"текст {phases.get('native_first_text')}")
    check("фазы native: конец ответной серии — последнее событие",
          phases.get("native_answer_full") == 900.0,
          f"полный {phases.get('native_answer_full')}")
    empty = compute_native_phases(events[:2], speech_end)
    check("фазы native: без ответа после конца речи — все None (collapsed)",
          all(v is None for v in empty.values()),
          str(empty))

    # --- 04: чек-лист на синтетике ---
    from src.apps.compare import build_checklist
    cascade_doc = {"phrases": [{"id": "p1",
                                "asr_text": "какой у меня баланс",
                                "text_out": "у вас двадцать пять тысяч рублей"}]}
    moshi_doc = {"phrases": [{"id": "p1",
                              "projection": "Your balance is twenty five thousand rubles."}]}
    stub_manifest = {"phrases": [{"id": "p1", "expected_terms": ["баланс"]}]}
    checklist = build_checklist(cascade_doc, moshi_doc, stub_manifest)
    item = checklist["terms_per_phrase"][0]
    check("чек-лист: термины найдены в тексте каскада",
          item.get("cascade_terms_found") is True,
          str(item.get("cascade_terms_found")))
    check("чек-лист: термины не найдены в английской проекции",
          item.get("native_terms_found") is False,
          f"доля кириллицы {item.get('native_cyrillic_share')}")

    # --- 05: каскад на фикстурах (VAD + распознавание) ---
    silence_ms = int(env("VAD_SILENCE_MS", "700"))
    vad, asr, llm, tts = build_components()
    utterance, tail_ms = segment_file(vad, audio)
    keywords = [w for w in phrases["phrase_1"]["text"].lower().split() if len(w) > 4]
    text_in = asr.transcribe(utterance)
    hits = sum(1 for w in keywords if w.rstrip(".,!?") in text_in.lower())
    check("каскад: VAD вырезал фразу, ключевые слова распознаны",
          len(utterance) < len(audio) * 0.9 and hits >= max(1, len(keywords) - 1),
          f"«{text_in}»")

    # --- 06: синтез ---
    pcm = tts.synth("Проверка синтеза речи на русском языке.")
    seconds = len(pcm) / tts.sample_rate
    check("синтез: аудио получено и ненулевое", 0.5 <= seconds <= 30,
          f"{seconds:.1f} с на предложение")

    # --- 07: свод каскада и native (артефакт сравнения) ---
    from src.apps.compare import SCHEMA as COMPARE_SCHEMA, build_compare
    cascade_stub = {
        "summary": {"first_audio": {"mean": 2600.0, "p50": 2550.0, "p95": 2900.0}},
        "stack": {"asr": "base int8"}, "phrases": [], "runs": [],
    }
    moshi_stub = {
        "summary": {"native_first_audio": {"mean": 620.0, "p50": 600.0, "p95": 700.0}},
        "stack": {"model": "moshiko (mlx)"}, "phrases": [], "runs": [],
    }
    compare = build_compare(cascade_stub, moshi_stub, manifest)
    d = compare["diff"]
    check("свод: схема и дифф первого звука",
          compare["schema"] == COMPARE_SCHEMA
          and d["faster"] == "native"
          and d["first_audio_p50_ms"] == 1950.0,
          f"p50 diff {d['first_audio_p50_ms']} мс, быстрее: {d['faster']}")
    check("свод: матрица решений — три сценария с полями для выбора",
          len(compare["matrix"]) == 3
          and all(m["choice"] is None and m["why"] is None for m in compare["matrix"]))

    # --- soft: живые части ---
    if env("LLM_BASE_URL") and llm is not None:
        soft_check("LLM: сервер отвечает", "проверяется прогоном measure --runs")
    else:
        soft_check("LLM: сервер отвечает", "LLM_BASE_URL не задан — ход пойдёт "
                   "через эхо-ответ, фазы ASR и синтеза меряются")
    if env("MOSHI_FAKE", "1") == "1":
        soft_check("Moshi: живой стенд", "MOSHI_FAKE=1 — замер идёт на FakeMoshi, "
                   "живой стенд проверяется прогоном measure_moshi с MOSHI_FAKE=0")
    else:
        soft_check("Moshi: живой стенд", "проверяется прогоном measure_moshi: прогрев и один ход")

    print(f"\nитог: {ok} ✓, {soft} ~, {fail} ✗")
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
