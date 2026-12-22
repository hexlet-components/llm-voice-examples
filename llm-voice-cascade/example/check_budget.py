#!/usr/bin/env python3
"""Проверятель домашнего задания «свой голосовой контур и дифф бюджета».

Проверяет budget-before.json и budget-after.json (схема voice-budget/1):
структуру, эталонный набор фраз, объём прогонов, пересчитывает перцентили
из сырых прогонов и проверяет эффект. Контур и сервер модели не
запускаются — проверяются только артефакты измерений.

  python check_budget.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

SCHEMA = "voice-budget/1"
PHASES = ["vad_tail", "asr", "llm_ttft", "llm_first_sentence",
          "tts_first_chunk", "first_audio", "llm_full", "tts_full"]
TARGET_PHASES = ["vad_tail", "asr", "llm_ttft", "llm_first_sentence",
                 "tts_first_chunk", "first_audio"]
REQUIRED_PHRASES = {
    "phrase_1": "Привет. Сколько занимает доставка в Казань?",
    "phrase_2": "Переведите тысячу двести рублей Маше на карту.",
    "phrase_3": "Покажи список документов по проекту Орион.",
}
MIN_RUNS = 5
TOLERANCE_MS = 2.0
IMPROVE_TARGET = 0.85   # целевая фаза: p95 after ≤ 85% p95 before

ok = 0
fail = 0


def check(name: str, condition: bool, detail: str = "") -> None:
    global ok, fail
    if condition:
        ok += 1
        print(f"  ✓ {name}" + (f" — {detail}" if detail else ""))
    else:
        fail += 1
        print(f"  ✗ {name}" + (f" — {detail}" if detail else ""))


def percentile(sorted_values: list[float], q: float) -> float:
    """Линейная интерполяция — как numpy.percentile по умолчанию и как в
    measure-скрипте занятия."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = (len(sorted_values) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return sorted_values[lo] * (1 - frac) + sorted_values[hi] * frac


def load(path: str) -> dict:
    p = Path(path)
    if not p.exists():
        sys.exit(f"нет файла {p.resolve()} — положите рядом с check_budget.py")
    return json.loads(p.read_text(encoding="utf-8"))


def structural_checks(label: str, doc: dict) -> None:
    check(f"[{label}] схема voice-budget/1", doc.get("schema") == SCHEMA,
          doc.get("schema", "нет поля"))
    stack = doc.get("stack", {})
    check(f"[{label}] в стеке указан сервер модели (llm непустое)",
          bool(str(stack.get("llm") or "").strip()))
    check(f"[{label}] не меньше {MIN_RUNS} прогонов на фразу",
          stack.get("runs_per_phrase", 0) >= MIN_RUNS,
          str(stack.get("runs_per_phrase")))
    phrases = {p.get("id"): p for p in doc.get("phrases", [])}
    missing = [pid for pid in REQUIRED_PHRASES if pid not in phrases]
    check(f"[{label}] эталонные три фразы присутствуют", not missing,
          f"нет: {missing}" if missing else "phrase_1..phrase_3")
    wrong = [pid for pid, text in REQUIRED_PHRASES.items()
             if pid in phrases and phrases[pid].get("expected") != text]
    check(f"[{label}] эталонные тексты дословно", not wrong,
          f"отличаются: {wrong}" if wrong else "")

    runs = doc.get("runs", [])
    by_phrase: dict[str, list[dict]] = {}
    for run in runs:
        by_phrase.setdefault(run.get("phrase_id", ""), []).append(run.get("phases", {}))
    short = {pid: len(rs) for pid, rs in by_phrase.items()
             if pid in REQUIRED_PHRASES and len(rs) < MIN_RUNS}
    check(f"[{label}] прогонов ≥ {MIN_RUNS} на каждую эталонную фразу",
          not short, str(short) if short else f"по {MIN_RUNS}+ на фразу")

    all_phases = [ph for rs in by_phrase.values() for ph in rs]
    incomplete = sum(1 for ph in all_phases if not all(k in ph for k in PHASES))
    # missing перечисляет фазы, которых в прогоне не было, в phases на их месте 0
    incomplete += sum(1 for run in runs if run.get("missing"))
    check(f"[{label}] все восемь фаз в каждом прогоне", incomplete == 0,
          f"неполных прогонов: {incomplete}")
    negative = [(k, v) for ph in all_phases for k, v in ph.items() if v < 0]
    check(f"[{label}] фазы положительные", not negative,
          str(negative[:3]) if negative else "")

    # пересчёт summary из сырых прогонов
    summary = doc.get("summary", {})
    mismatched = []
    for phase in PHASES:
        values = sorted(ph.get(phase, 0.0) for ph in all_phases)
        expected_mean = sum(values) / len(values)
        expected_p95 = percentile(values, 0.95)
        got = summary.get(phase, {})
        if abs(got.get("mean", -1e9) - expected_mean) > TOLERANCE_MS \
                or abs(got.get("p95", -1e9) - expected_p95) > TOLERANCE_MS:
            mismatched.append(phase)
    check(f"[{label}] summary пересчитан из runs (допуск {TOLERANCE_MS} мс)",
          not mismatched,
          f"не сходится: {mismatched}" if mismatched else "mean и p95 сходятся")
    inverted = [phase for phase in PHASES
                if summary.get(phase, {}).get("p95", 0) < summary.get(phase, {}).get("p50", 1e9)]
    check(f"[{label}] p95 ≥ p50 по всем фазам", not inverted,
          str(inverted) if inverted else "")


def main() -> None:
    print("Проверка домашнего задания «голосовой контур: дифф бюджета фаз»\n")

    before = load("budget-before.json")
    after = load("budget-after.json")

    structural_checks("before", before)
    structural_checks("after", after)

    check("[after] technique заполнено",
          len(str(after.get("technique") or "").strip()) >= 10,
          (after.get("technique") or "")[:60])

    b95 = before.get("summary", {}).get("first_audio", {}).get("p95")
    a95 = after.get("summary", {}).get("first_audio", {}).get("p95")
    check("эффект: first_audio.p95 уменьшился",
          isinstance(b95, (int, float)) and isinstance(a95, (int, float)) and a95 < b95,
          f"{b95} → {a95} мс")

    improved = []
    for phase in TARGET_PHASES:
        bp = before.get("summary", {}).get(phase, {}).get("p95")
        ap = after.get("summary", {}).get(phase, {}).get("p95")
        if isinstance(bp, (int, float)) and isinstance(ap, (int, float)) and bp > 0 \
                and ap <= bp * IMPROVE_TARGET:
            improved.append(f"{phase}: {bp:.0f} → {ap:.0f} мс")
    accuracy_gain = False   # приём про точность: эталонные фразы стали дословными
    b_asr = {p.get("id"): p.get("asr_text", "") for p in before.get("phrases", [])}
    a_asr = {p.get("id"): p.get("asr_text", "") for p in after.get("phrases", [])}
    hit_before = sum(1 for pid, text in REQUIRED_PHRASES.items()
                     if text.lower() in (b_asr.get(pid, "") or "").lower())
    hit_after = sum(1 for pid, text in REQUIRED_PHRASES.items()
                    if text.lower() in (a_asr.get(pid, "") or "").lower())
    if hit_after > hit_before:
        accuracy_gain = True
    check(f"эффект: целевая фаза ≥15% по p95 (или точность распознавания выросла)",
          bool(improved) or accuracy_gain,
          "; ".join(improved) if improved else
          f"точность: {hit_before} → {hit_after} эталонных фраз дословно")

    print(f"\nитог: {ok} ✓, {fail} ✗")
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
