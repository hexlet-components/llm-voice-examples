#!/usr/bin/env python3
"""Сводит замер каскада и замер native-модели в один артефакт.

Артефакт — s2s-compare.json: дифф первого звука, автоматическая часть
чек-листа качества и каркас матрицы «сценарий → архитектура».

  python -m src.apps.compare \
      --cascade s2s-baseline.json --native s2s-moshi.json \
      --out s2s-compare.json

  # замер каскада снят без отдельного прогрева: первый прогон холодный
  python -m src.apps.compare --cascade ../../llm-voice-cascade/example/budget.json --cascade-warmup 1

Автомат проверяет только то, что проверяется без ушей: термины
(числа, имена) в текстах обеих сторон и долю кириллицы в текстовом
потоке native-модели. Короткие реплики собеседника и перебивание —
ручные поля: они заполняются по живому разговору, автомату не поддаются.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import json
from pathlib import Path

from src.apps.measure_moshi import percentile

SCHEMA = "s2s-compare/1"

# каркас матрицы «сценарий → архитектура»: студент заполняет choice/why
MATRIX_SCENARIOS = [
    {
        "scenario": "колл-центр: тысячи одновременных звонков, нужен контроль и аудит",
        "choice": None,
        "why": None,
    },
    {
        "scenario": "живой собеседник: перебивания, эмоции, разговор на равных",
        "choice": None,
        "why": None,
    },
    {
        "scenario": "голос-надстройка над чат-ботом: агентный контур уже есть",
        "choice": None,
        "why": None,
    },
]

ARCHITECTURES = "каскад | native | гибрид"


def _contains_any(text: str, terms: list[str]) -> bool:
    low = text.lower()
    return any(term.lower() in low for term in terms)


def _terms_hit(text: str, terms: list[str]) -> list[str]:
    """Термины, которые нашлись в тексте (подстрокой, без учёта регистра)."""
    return [term for term in terms if _contains_any(text, [term])]


def _cyrillic_share(text: str) -> float:
    """Доля кириллических букв среди букв текста (пустой текст → 0.0)."""
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    cyr = sum(1 for ch in letters if "Ѐ" <= ch <= "ӿ" or ch in "ёЁ")
    return round(cyr / len(letters), 3)


def _same_phrase(side_phrase: dict, manifest_phrase: dict) -> bool:
    """Сторона замера записала ту же фразу, что в manifest.

    Артефакт без поля expected (как синтетика smoke) считается своим;
    с другим expected — замер снят на другом наборе фраз, и термины
    по нему сравнивать нельзя.
    """
    expected = side_phrase.get("expected")
    text = manifest_phrase.get("text")
    return expected is None or text is None or expected == text


def build_checklist(cascade_doc: dict, moshi_doc: dict, manifest: dict) -> dict:
    """Шаг 4: автоматическая часть чек-листа сравнения.

    Для каждой фразы manifest ищем её expected_terms в тексте каскада
    (asr_text + text_out) и в текстовой проекции native-модели, плюс
    долю кириллицы в проекции. *_terms_hit — найденные термины,
    *_terms_found — нашлись все. Фразы нет в артефакте стороны или она
    записана с другим текстом — поле остаётся None: нет данных.
    Короткие реплики собеседника и перебивание — ручные поля, автомат
    их не судит.
    """
    cascade_by_id = {p.get("id"): p for p in cascade_doc.get("phrases", [])}
    native_by_id = {p.get("id"): p for p in moshi_doc.get("phrases", [])}

    items = []
    for phrase in manifest.get("phrases", []):
        phrase_id = phrase.get("id")
        terms = phrase.get("expected_terms", [])
        item = {
            "phrase_id": phrase_id,
            "expected_terms": terms,
            "cascade_terms_found": None,
            "native_terms_found": None,
            "cascade_terms_hit": None,
            "native_terms_hit": None,
            "cascade_text": "",
            "native_projection": "",
            "native_cyrillic_share": None,
        }

        cascade = cascade_by_id.get(phrase_id)
        if cascade is not None and _same_phrase(cascade, phrase):
            parts = [cascade.get("asr_text", ""), cascade.get("text_out", "")]
            item["cascade_text"] = " ".join(t for t in parts if t).strip()
            hit = _terms_hit(item["cascade_text"], terms)
            item["cascade_terms_hit"] = hit
            item["cascade_terms_found"] = len(hit) == len(terms)

        native = native_by_id.get(phrase_id)
        if native is not None and _same_phrase(native, phrase):
            projection = native.get("projection", "")
            item["native_projection"] = projection
            hit = _terms_hit(projection, terms)
            item["native_terms_hit"] = hit
            item["native_terms_found"] = len(hit) == len(terms)
            item["native_cyrillic_share"] = _cyrillic_share(projection)

        items.append(item)

    return {
        "terms_per_phrase": items,
        "backchannel_manual": None,
        "backchannel_note": "короткие реплики собеседника («угу», «а»): "
        "пережили ли их обе стороны в живом разговоре",
        "barge_in_manual": None,
        "barge_in_note": "перебивание: каскад — инженерия, "
        "native — свойство архитектуры",
    }


def _native_runs(moshi_doc: dict) -> dict:
    """Счёт прогонов native: всего, collapsed, с плохим темпом, без аннотации."""
    runs = moshi_doc.get("runs", [])
    n_runs = len(runs)
    n_collapsed = sum(1 for r in runs if r.get("collapsed"))
    return {
        "n_runs": n_runs,
        "n_collapsed": n_collapsed,
        "collapsed_share": round(n_collapsed / n_runs, 3) if n_runs else None,
        "n_pacing_bad": sum(1 for r in runs if r.get("pacing_ok") is False),
        "n_approx_zero": sum(1 for r in runs if r.get("approx_zero")),
    }


def _notes(cascade_doc: dict, moshi_doc: dict, manifest: dict) -> list[str]:
    """Оговорки, без которых дифф читается неверно."""
    notes = []
    if (moshi_doc.get("stack") or {}).get("fake"):
        notes.append(
            "native измерена на FakeMoshi: задержки заданы сценарием, "
            "дифф проверяет механику замера и о модели ничего не говорит"
        )
    manifest_by_id = {p.get("id"): p for p in manifest.get("phrases", [])}
    cascade_phrases = cascade_doc.get("phrases", [])
    if any(
        p.get("id") not in manifest_by_id
        or not _same_phrase(p, manifest_by_id[p.get("id")])
        for p in cascade_phrases
    ):
        notes.append(
            "каскад снят на других фразах, чем в manifest: "
            "дифф первого звука сравнивает разные наборы"
        )
    if any(r.get("approx_zero") for r in moshi_doc.get("runs", [])):
        notes.append(
            "у части прогонов native ноль шкалы — конец файла (approx_zero): "
            "тишина после речи выпала из задержки native"
        )
    return notes


def warm_first_audio(cascade_doc: dict, warmup: int) -> dict:
    """first_audio каскада по прогонам после прогрева: первые warmup
    прогонов (холодный сервер модели) в сводку не идут."""
    values = sorted(
        r["phases"]["first_audio"]
        for r in cascade_doc.get("runs", [])[warmup:]
        if (r.get("phases") or {}).get("first_audio") is not None
    )
    if not values:
        return {}
    return {
        "mean": round(sum(values) / len(values), 1),
        "p50": round(percentile(values, 0.50), 1),
        "p95": round(percentile(values, 0.95), 1),
    }


def build_compare(
    cascade_doc: dict, moshi_doc: dict, manifest: dict, cascade_warmup: int = 0
) -> dict:
    """Шаг 5: дифф первых звуков + чек-лист + каркас матрицы.

    Дифф — каскад минус native по mean/p50/p95 first_audio против
    native_first_audio: обе метрики считаются от конца речи. Плюс —
    native быстрее. Рядом счёт collapsed-прогонов native: в перцентили
    они не попали, поэтому их доля стоит отдельно. cascade_warmup > 0 —
    сводка каскада пересчитывается без первых прогонов (прогрев).
    """
    if cascade_warmup > 0:
        cascade_fa = warm_first_audio(cascade_doc, cascade_warmup)
    else:
        cascade_fa = (cascade_doc.get("summary") or {}).get("first_audio") or {}
    native_fa = (moshi_doc.get("summary") or {}).get("native_first_audio") or {}

    diff: dict = {}
    for stat in ("mean", "p50", "p95"):
        c, n = cascade_fa.get(stat), native_fa.get(stat)
        diff[f"first_audio_{stat}_ms"] = (
            round(c - n, 1) if c is not None and n is not None else None
        )
    p50 = diff["first_audio_p50_ms"]
    if p50 is None:
        diff["faster"] = "не измерено"
    elif p50 > 0:
        diff["faster"] = "native"
    elif p50 < 0:
        diff["faster"] = "каскад"
    else:
        diff["faster"] = "поровну"

    return {
        "schema": SCHEMA,
        "generated": datetime.datetime.now().isoformat(timespec="seconds"),
        "cascade": {
            "file": cascade_doc.get("_source_file"),
            "stack": cascade_doc.get("stack"),
            "warmup_runs_dropped": cascade_warmup,
            "first_audio": cascade_fa or None,
        },
        "native": {
            "file": moshi_doc.get("_source_file"),
            "stack": moshi_doc.get("stack"),
            "native_first_audio": native_fa or None,
            "runs": _native_runs(moshi_doc),
        },
        "diff": diff,
        "notes": _notes(cascade_doc, moshi_doc, manifest),
        "checklist": build_checklist(cascade_doc, moshi_doc, manifest),
        "matrix": copy.deepcopy(MATRIX_SCENARIOS),
        "matrix_choices": ARCHITECTURES,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="свод каскада и native-модели в артефакт сравнения"
    )
    parser.add_argument("--cascade", default="s2s-baseline.json")
    parser.add_argument(
        "--cascade-warmup",
        type=int,
        default=0,
        help="сколько первых прогонов каскада не брать в сводку (прогрев)",
    )
    parser.add_argument("--native", default="s2s-moshi.json")
    parser.add_argument("--manifest", default="fixtures/manifest.json")
    parser.add_argument("--out", default="s2s-compare.json")
    args = parser.parse_args()

    cascade_doc = json.loads(Path(args.cascade).read_text(encoding="utf-8"))
    moshi_doc = json.loads(Path(args.native).read_text(encoding="utf-8"))
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    cascade_doc["_source_file"] = args.cascade
    moshi_doc["_source_file"] = args.native

    doc = build_compare(cascade_doc, moshi_doc, manifest, args.cascade_warmup)
    Path(args.out).write_text(
        json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    d = doc["diff"]
    runs = doc["native"]["runs"]
    cascade_p50 = (doc["cascade"]["first_audio"] or {}).get("p50")
    native_p50 = (doc["native"]["native_first_audio"] or {}).get("p50")
    print(
        f"первый звук (p50): каскад {cascade_p50} мс — native {native_p50} мс "
        f"→ быстрее: {d['faster']}"
    )
    print(
        f"разрыв каскад − native: среднее {d['first_audio_mean_ms']} мс, "
        f"p50 {d['first_audio_p50_ms']} мс, p95 {d['first_audio_p95_ms']} мс"
    )
    print(
        f"прогонов native: {runs['n_runs']}, collapsed {runs['n_collapsed']}, "
        f"темп сорван {runs['n_pacing_bad']}"
    )
    for item in doc["checklist"]["terms_per_phrase"]:
        print(
            f"  {item['phrase_id']}: термины каскад {item['cascade_terms_found']}, "
            f"native {item['native_terms_found']}, "
            f"кириллица native {item['native_cyrillic_share']}"
        )
    for note in doc["notes"]:
        print(f"оговорка: {note}")
    print(f"артефакт: {args.out} (схема {SCHEMA})")


if __name__ == "__main__":
    main()
