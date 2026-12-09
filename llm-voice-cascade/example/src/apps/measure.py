#!/usr/bin/env python3
"""Снимает бюджет фаз конвейера на фиксированном наборе фраз → budget.json.

Артефакт занятия: таблица «фаза × среднее × p50 × p95». Этот же формат —
артефакт домашнего задания (budget-before.json / budget-after.json):
проверятель валидирует схему и считает дифф.

  python -m src.apps.measure --runs 5                 # overlap-контур → budget.json
  python -m src.apps.measure --runs 5 --no-overlap    # наивный контур
  python -m src.apps.measure --out budget-after.json  # после приёма ускорения

Перцентили вместо средних: одна пауза «пользователь задумался» в живом
режиме ломает среднее, но не p95 честного прогона.
"""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path

from src.core.assembly import build_components
from src.core.audio import read_wav
from src.core.pipeline import run_turn

SCHEMA = "voice-budget/1"
PHASES = [
    "vad_tail",
    "asr",
    "llm_ttft",
    "llm_first_sentence",
    "tts_first_chunk",
    "first_audio",
    "llm_full",
    "tts_full",
]


def percentile(sorted_values: list[float], q: float) -> float:
    """Линейная интерполяция, как у numpy.percentile (default)."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = (len(sorted_values) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return float(sorted_values[lo] * (1 - frac) + sorted_values[hi] * frac)


def summarize(runs: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """runs — список словарей фаз одного прогона → фаза × mean × p50 × p95."""
    summary = {}
    for phase in PHASES:
        values = sorted(r.get(phase, 0.0) for r in runs)
        summary[phase] = {
            "mean": round(sum(values) / len(values), 1),
            "p50": round(percentile(values, 0.50), 1),
            "p95": round(percentile(values, 0.95), 1),
        }
    return summary


def measure(fixtures_dir: Path, runs: int, overlap: bool) -> dict:
    manifest = json.loads((fixtures_dir / "manifest.json").read_text(encoding="utf-8"))
    vad, asr, llm, tts = build_components()

    stack_llm = None
    if llm is not None:
        stack_llm = f"{llm.model}"
    doc = {
        "schema": SCHEMA,
        "generated": datetime.datetime.now().isoformat(timespec="seconds"),
        "stack": {
            # подписи из контракта блоков: распознаватель отдаёт size и
            # compute_type, синтезатор voice и sample_rate, имя класса
            # показывает реализацию (ASR_ENGINE, TTS_ENGINE)
            "asr": f"{type(asr).__name__} {asr.size} ({asr.compute_type})",
            "llm": stack_llm,
            "tts": f"{type(tts).__name__}, голос {tts.voice} @ {tts.sample_rate} Гц",
            "overlap": overlap,
            "runs_per_phrase": runs,
        },
        "phrases": [],
        "runs": [],
        "summary": {},
    }

    all_runs: list[dict] = []
    for phrase in manifest["phrases"]:
        audio = read_wav(fixtures_dir / f"{phrase['id']}.wav")
        print(f"{phrase['id']}: «{phrase['text']}» — {runs} прогонов...")
        for i in range(runs):
            run = run_turn(vad, asr, llm, tts, phrase["id"], audio, overlap=overlap)
            phases = run.phases()
            doc["runs"].append({"phrase_id": phrase["id"], "phases": phases})
            all_runs.append(phases)
            print(
                f"  прогон {i + 1}: first_audio={phases['first_audio']} мс, "
                f"распознано: «{run.text_in}»"
            )
        doc["phrases"].append(
            {"id": phrase["id"], "expected": phrase["text"], "asr_text": run.text_in}
        )

    doc["summary"] = summarize(all_runs)
    return doc


def print_table(summary: dict[str, dict[str, float]], overlap: bool) -> None:
    mode = "конвейер (overlap)" if overlap else "наивный контур"
    print(f"\nБюджет фаз, {mode}:")
    header = f"  {'фаза':<22}{'среднее':>10}{'p50':>10}{'p95':>10}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for phase in PHASES:
        s = summary[phase]
        mark = "  ← первый звук" if phase == "first_audio" else ""
        print(
            f"  {phase:<22}{s['mean']:>9.0f} мс{s['p50']:>9.0f} мс"
            f"{s['p95']:>9.0f} мс{mark}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="бюджет фаз голосового контура")
    parser.add_argument("--fixtures", default="fixtures")
    parser.add_argument("--runs", type=int, default=5, help="прогонов на фразу")
    parser.add_argument("--out", default="budget.json")
    parser.add_argument(
        "--no-overlap",
        action="store_true",
        help="наивный контур: полный ответ LLM, потом весь синтез",
    )
    args = parser.parse_args()

    doc = measure(Path(args.fixtures), args.runs, overlap=not args.no_overlap)
    Path(args.out).write_text(
        json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print_table(doc["summary"], overlap=not args.no_overlap)
    print(f"\nартефакт: {args.out} (схема {SCHEMA})")


if __name__ == "__main__":
    main()
