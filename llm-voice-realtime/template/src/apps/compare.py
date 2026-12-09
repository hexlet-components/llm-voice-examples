#!/usr/bin/env python3
"""Сводит замер каскада и замер native-модели в один артефакт.

Артефакт — s2s-compare.json: дифф первого звука, автоматическая часть
чек-листа качества и каркас матрицы «сценарий → архитектура».

  python -m src.apps.compare \
      --cascade s2s-baseline.json --native s2s-moshi.json \
      --out s2s-compare.json

Автомат проверяет только то, что честно проверяется без ушей: термины
(числа, имена) в текстах обеих сторон и долю кириллицы в проекции
native-модели. Канальные фразы и перебивание — ручные поля: они
заполняются по живому демо, автомату они не поддаются.
"""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path

SCHEMA = "s2s-compare/1"

# каркас матрицы «сценарий → архитектура»: студент заполняет choice/why
MATRIX_SCENARIOS = [
    {"scenario": "колл-центр: тысячи одновременных звонков, нужен контроль и аудит",
     "choice": None, "why": None},
    {"scenario": "живой собеседник: перебивания, эмоции, разговор на равных",
     "choice": None, "why": None},
    {"scenario": "голос-надстройка над чат-ботом: агентный контур уже есть",
     "choice": None, "why": None},
]

ARCHITECTURES = "каскад | native | гибрид"


def _contains_any(text: str, terms: list[str]) -> bool:
    low = text.lower()
    return any(term.lower() in low for term in terms)


def _cyrillic_share(text: str) -> float:
    """Доля кириллических букв среди букв текста (пустой текст → 0.0)."""
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    cyr = sum(1 for ch in letters if "Ѐ" <= ch <= "ӿ" or ch in "ёЁ")
    return round(cyr / len(letters), 3)


def build_checklist(cascade_doc: dict, moshi_doc: dict, manifest: dict) -> dict:
    """TODO(шаг 4): автоматическая часть чек-листа сравнения.

    1. для каждой фразы возьмите expected_terms из manifest;
    2. найдите термины в тексте каскада (asr_text + text_out);
    3. найдите термины в текстовой проекции native-модели;
    4. посчитайте долю кириллицы в проекции (русский язык или нет).

    Пока не заполнено — все поля None: свод пишется, автоматика
    чек-листа пустая.
    """
    return {"terms_per_phrase": [
        {"phrase_id": p.get("id"), "expected_terms": p.get("expected_terms", []),
         "cascade_terms_found": None, "native_terms_found": None,
         "cascade_text": "", "native_projection": "",
         "native_cyrillic_share": None}
        for p in manifest.get("phrases", [])],
        "backchannel_manual": None,
        "backchannel_note": "канальные фразы («угу», «а»): пережили ли обе стороны живой разговор",
        "barge_in_manual": None,
        "barge_in_note": "перебивание: каскад — инженерия, native — свойство архитектуры",
    }


def build_compare(cascade_doc: dict, moshi_doc: dict, manifest: dict) -> dict:
    """TODO(шаг 5): дифф первых звуков + чек-лист + каркас матрицы.

    1. возьмите summary first_audio (каскад) и native_first_audio
       (native) из обоих артефактов;
    2. посчитайте разрыв mean/p50/p95: каскад минус native, плюс число —
       native быстрее;
    3. посчитайте collapsed-прогоны native;
    4. соберите чек-лист (шаг 4) и матрицу: три сценария из
       MATRIX_SCENARIOS, у студента заполняются choice и why.

    Пока не заполнено — diff пустой («не измерено»), свод сохраняется.
    """
    return {
        "schema": SCHEMA,
        "generated": datetime.datetime.now().isoformat(timespec="seconds"),
        "cascade": {"file": cascade_doc.get("_source_file"), "stack": cascade_doc.get("stack")},
        "native": {"file": moshi_doc.get("_source_file"), "stack": moshi_doc.get("stack")},
        "diff": {"first_audio_mean_ms": None, "first_audio_p50_ms": None,
                 "first_audio_p95_ms": None, "faster": "не измерено"},
        "checklist": build_checklist(cascade_doc, moshi_doc, manifest),
        "matrix": json.loads(json.dumps(MATRIX_SCENARIOS)),
        "matrix_choices": ARCHITECTURES,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="свод каскада и native-модели в артефакт сравнения")
    parser.add_argument("--cascade", default="s2s-baseline.json")
    parser.add_argument("--native", default="s2s-moshi.json")
    parser.add_argument("--manifest", default="fixtures/manifest.json")
    parser.add_argument("--out", default="s2s-compare.json")
    args = parser.parse_args()

    cascade_doc = json.loads(Path(args.cascade).read_text(encoding="utf-8"))
    moshi_doc = json.loads(Path(args.native).read_text(encoding="utf-8"))
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    cascade_doc["_source_file"] = args.cascade
    moshi_doc["_source_file"] = args.native

    doc = build_compare(cascade_doc, moshi_doc, manifest)
    Path(args.out).write_text(json.dumps(doc, ensure_ascii=False, indent=2),
                              encoding="utf-8")
    d = doc["diff"]
    print(f"первый звук (p50): каскад "
          f"{cascade_doc.get('summary', {}).get('first_audio', {}).get('p50')} мс — "
          f"native {moshi_doc.get('summary', {}).get('native_first_audio', {}).get('p50')} мс "
          f"→ быстрее: {d['faster']}")
    print(f"артефакт: {args.out} (схема {SCHEMA})")


if __name__ == "__main__":
    main()
