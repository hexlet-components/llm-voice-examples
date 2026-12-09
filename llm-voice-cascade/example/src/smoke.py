#!/usr/bin/env python3
"""Smoke примера «голосовой контур из блоков». Галочки — реальные прогоны:
нормализация, VAD, распознавание, синтез меряются на файлах fixtures/.
Живой режим (микрофон) smoke не трогает — он проверяется руками.

  python -m src.smoke
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from src.blocks.llm import iter_sentences
from src.blocks.tts.normalize import normalize, number_words
from src.blocks.vad import VadSegmenter, segment_file
from src.core.assembly import build_components
from src.core.audio import read_wav
from src.core.config import env, load_env
from src.core.phases import PhaseRun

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


def main() -> None:
    load_env()
    manifest = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))
    phrases = {p["id"]: p for p in manifest["phrases"]}

    print("Смок примера «голосовой контур из блоков»\n")

    # --- 01: нормализация текста для синтеза ---
    n1 = normalize("Перевожу 1000 ₽ Маше")
    n2 = normalize("Комиссия 12% от суммы")
    n3 = normalize("Перевожу 2000 ₽ Маше")
    check("нормализация: сумма в винительном", n1 == "Перевожу тысячу рублей Маше", n1)
    check("нормализация: проценты словами", "двенадцать процентов" in n2, n2)
    check(
        "нормализация: «две тысячи», а не «двух тысячи»",
        n3 == "Перевожу две тысячи рублей Маше",
        n3,
    )
    check(
        "нормализация: числа словами",
        number_words(1200) == "тысяча двести",
        number_words(1200),
    )
    pieces = list(
        iter_sentences(
            iter(["Да. ", "Перевод на тысячу рублей готов. ", "Подтверждаете?"]),
            min_chars=8,
        )
    )
    check(
        "предложения: короткое «Да.» склеено со следующим, поток не встал",
        pieces == ["Да. Перевод на тысячу рублей готов.", "Подтверждаете?"],
        str(pieces),
    )

    # --- 02: VAD вырезает фразу, платя порогом тишины ---
    silence_ms = int(env("VAD_SILENCE_MS", "700"))
    vad = VadSegmenter(silence_ms=silence_ms)
    audio = read_wav(FIXTURES / "phrase_1.wav")
    utterance, tail_ms = segment_file(vad, audio)
    check(
        "VAD: фраза вырезана до конца файла (решение по порогу тишины)",
        len(utterance) < len(audio) * 0.9,
        f"{len(utterance) / 16000:.1f} с из {len(audio) / 16000:.1f} с файла",
    )
    check(
        "VAD: пауза до решения равна порогу", tail_ms == silence_ms, f"{tail_ms:.0f} мс"
    )

    # --- 03: распознавание (первый прогон качает веса Whisper) ---
    vad2, asr, llm, tts = build_components()
    keywords = [w for w in phrases["phrase_1"]["text"].lower().split() if len(w) > 4]
    text_in = asr.transcribe(utterance)
    hit = sum(1 for w in keywords if w.rstrip(".,!?") in text_in.lower())
    check(
        "распознавание: ключевые слова фразы найдены",
        hit >= max(1, len(keywords) - 1),
        f"«{text_in}»",
    )

    # --- 04: сервер модели ---
    llm_works = False
    if env("LLM_BASE_URL") and llm is not None:
        try:
            deltas = llm.stream_deltas("Скажи одно слово: готов")
            first = next(iter_sentences(deltas, min_chars=1), None)
            llm_works = first is not None
            check(
                "LLM: сервер отвечает по OpenAI-контракту",
                llm_works,
                f"«{first}»" if first else "пустой поток",
            )
        except Exception as e:  # noqa: BLE001
            check("LLM: сервер отвечает по OpenAI-контракту", False, str(e)[:120])
    else:
        soft_check(
            "LLM: сервер отвечает",
            "LLM_BASE_URL не задан — ход пойдёт "
            "через эхо-ответ, остальные фазы меряются",
        )

    # --- 05: синтез ---
    pcm = tts.synth("Проверка синтеза речи на русском языке.")
    seconds = len(pcm) / tts.sample_rate
    check(
        "синтез: аудио получено и ненулевое",
        0.5 <= seconds <= 30,
        f"{seconds:.1f} с на предложение",
    )

    # --- 06: конвейер против наивного контура ---
    if llm_works:
        from src.core.pipeline import run_turn

        # фиксированный промпт с двумя предложениями: конвейерный выигрыш
        # структурный (синтез №2 идёт во время генерации №3), а не шум LLM
        two_sentences = (
            "Ответь ровно двумя короткими предложениями: почему море солёное?"
        )

        def one_turn(overlap: bool) -> PhaseRun:
            return run_turn(
                VadSegmenter(silence_ms=silence_ms),
                asr,
                llm,
                tts,
                "smoke",
                audio,
                overlap=overlap,
                question=two_sentences,
            )

        fast = one_turn(True)
        slow = one_turn(False)
        if "synth_1_start" not in fast.events or "synth_1_start" not in slow.events:
            check(
                "конвейер: ход с ответом модели",
                False,
                f"эхо-путь: «{fast.text_out[:100]}»",
            )
            print(f"\nитог: {ok} ✓, {soft} ~, {fail} ✗")
            sys.exit(1)
        check(
            "конвейер: синтез №1 стартовал до конца генерации",
            fast.events["synth_1_start"] < fast.events["llm_done"],
            f"старт синтеза {fast.events['synth_1_start']:.0f} мс "
            f"при генерации до {fast.events['llm_done']:.0f} мс",
        )
        check(
            "наивный контур: синтез только после полного ответа",
            slow.events["synth_1_start"] >= slow.events["llm_done"],
            f"старт синтеза {slow.events['synth_1_start']:.0f} мс "
            f"при генерации до {slow.events['llm_done']:.0f} мс",
        )
        # латентность мерим минимумом из двух прогонов: шум LLM (TTFT) —
        # не свойство контура, а погода на сервере
        fast_min = min(
            fast.phases()["first_audio"], one_turn(True).phases()["first_audio"]
        )
        slow_min = min(
            slow.phases()["first_audio"], one_turn(False).phases()["first_audio"]
        )
        check(
            "конвейер: первый звук не позже наивного контура",
            fast_min <= slow_min,
            f"{fast_min:.0f} мс против {slow_min:.0f} мс (минимум из 2)",
        )
    else:
        soft_check(
            "конвейер: overlap против наивного",
            "нужен сервер модели; сравнение делается в measure.py "
            "--runs 5 и measure.py --no-overlap",
        )

    # --- 07: формат артефакта budget.json ---
    from src.apps.measure import PHASES, summarize

    fake_runs = [
        {
            "first_audio": 900.0 + i * 100,
            "asr": 300.0 + i * 10,
            "vad_tail": 700.0,
            "llm_ttft": 120.0,
            "tts_first_chunk": 200.0,
            "llm_first_sentence": 400.0,
            "llm_full": 1500.0,
            "tts_full": 800.0,
        }
        for i in range(5)
    ]
    summary = summarize(fake_runs)
    first_audio = summary["first_audio"]
    check(
        "артефакт: summarize даёт mean/p50/p95 по всем фазам",
        set(summary) == set(PHASES) and first_audio["p95"] >= first_audio["p50"],
        f"first_audio p50={first_audio['p50']} p95={first_audio['p95']}",
    )

    print(f"\nитог: {ok} ✓, {soft} ~, {fail} ✗")
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
