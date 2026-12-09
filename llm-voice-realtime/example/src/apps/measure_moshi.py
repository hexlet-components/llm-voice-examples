#!/usr/bin/env python3
"""Снимает бюджет native-модели на тех же фикстурах, что и каскад.

Артефакт — s2s-moshi.json: события хода с честными отметками времени и
фазы «конец речи → …». Обе стороны сравнения считаются от одного нуля
шкалы — конца речи из manifest (speech_end_ms), иначе дифф фиктивный.

  python -m src.apps.measure_moshi --runs 3            # → s2s-moshi.json
  python -m src.apps.measure_moshi --zero file-end     # ноль шкалы — конец файла

  Без весов и Apple Silicon ставьте MOSHI_FAKE=1: тот же замер идёт
  на FakeMoshi — годится для проверки механики, не для диффа.

Модель подаётся «как живой микрофон»: кадры по 80 мс уходят в реальном
темпе; дрейф больше DRIFT_LIMIT_MS помечает прогон pacing_ok=False —
такой прогон в перцентили не должен попадать без оговорки.
"""

from __future__ import annotations

import argparse
import datetime
import json
import time
from pathlib import Path

import numpy as np

from src.blocks.s2s import FakeMoshi, MoshiVoice, build_moshi
from src.blocks.s2s.resample import (
    FRAME_MS,
    MOSHI_SAMPLE_RATE,
    resample,
    to_frames,
)
from src.core.audio import SAMPLE_RATE, read_wav
from src.core.config import env

SCHEMA = "s2s-moshi/1"
NATIVE_PHASES = [
    "native_first_frame",
    "native_first_audio",
    "native_first_text",
    "native_answer_full",
]
RUN_TIMEOUT_MS = 12000  # модель молчит или ушла в английский -> collapsed
SLEEP_STEP_MS = 40  # шаг опроса событий после конца входа
DRIFT_LIMIT_MS = 20.0  # дрейф темпа подачи, выше — прогон нечистый
RMS_SILENCE = 0.002  # порог «кадр — тишина», тот же, что в обёртке


def frame_rms(pcm: np.ndarray) -> float:
    """RMS int16-кадра, нормированный в [-1, 1]."""
    x = pcm.astype(np.float64) / 32768.0
    return float(np.sqrt(np.mean(x * x))) if len(x) else 0.0


def compute_native_phases(
    events: list[tuple[str, object, float]], speech_end_ms: float
) -> dict[str, float | None]:
    """Фазы хода от нуля шкалы «пользователь договорил».

    События до speech_end_ms отбрасываются: full-duplex модель шумит
    во время речи пользователя легально, это не ответ. Дальше:

    - native_first_frame — первый аудио-кадр после конца речи;
    - native_first_audio — первый нетихий кадр (RMS > RMS_SILENCE),
      сопоставим с first_audio каскада;
    - native_first_text — первый непустой токен текстовой проекции;
    - native_answer_full — последнее содержательное событие ответа
      (нетихий кадр или непустой токен).

    Ответа после конца речи нет — фаза остаётся None; прогон без
    native_first_audio замер помечает collapsed.
    """
    after = [
        (kind, payload, round(t_rel - speech_end_ms, 1))
        for kind, payload, t_rel in sorted(events, key=lambda e: e[2])
        if t_rel > speech_end_ms
    ]
    frames = [(payload, t) for kind, payload, t in after if kind == "audio"]
    sounds = [t for payload, t in frames if frame_rms(payload) > RMS_SILENCE]
    words = [t for kind, payload, t in after if kind == "text" and str(payload).strip()]
    return {
        "native_first_frame": frames[0][1] if frames else None,
        "native_first_audio": sounds[0] if sounds else None,
        "native_first_text": words[0] if words else None,
        "native_answer_full": max(sounds + words, default=None),
    }


def collect_run(
    moshi: FakeMoshi | MoshiVoice, frames: list[np.ndarray], timeout_ms: float
) -> tuple[list[tuple[str, object, float]], bool]:
    """Подача фикстуры «как живой микрофон» + сбор событий хода.

    Кадр i уходит в момент i·80 мс от старта; сон до слота. После конца
    входа — опрос до конца ответа или таймаута. pacing_ok — темп не
    отстал больше DRIFT_LIMIT_MS.
    """
    moshi.start_run(max_seconds=timeout_ms / 1000)
    events: list[tuple[str, object, float]] = []
    pacing_ok = True
    t0 = time.perf_counter()

    for i, frame in enumerate(frames):
        target = i * FRAME_MS
        lag = (time.perf_counter() - t0) * 1000 - target
        if lag < 0:
            time.sleep(-lag / 1000)
        if lag > DRIFT_LIMIT_MS:
            pacing_ok = False
            t0 += lag / 1000  # перебаза: меряем локальные провалы, не накопление
        moshi.push(frame)
        events.extend(moshi.poll())

    moshi.end_input()
    while not getattr(moshi, "done", True):
        if (time.perf_counter() - t0) * 1000 > timeout_ms:
            break  # collapsed: таймаут — тоже результат, помечаем ниже
        time.sleep(SLEEP_STEP_MS / 1000)
        events.extend(moshi.poll())
    events.extend(moshi.poll())
    return events, pacing_ok


def measure(
    fixtures_dir: Path, runs: int, timeout_ms: float, zero_at_file_end: bool = False
) -> dict:
    manifest = json.loads((fixtures_dir / "manifest.json").read_text(encoding="utf-8"))
    moshi = build_moshi()
    fake = type(moshi).__name__ == "FakeMoshi"

    doc: dict = {
        "schema": SCHEMA,
        "generated": datetime.datetime.now().isoformat(timespec="seconds"),
        "stack": {
            "model": "moshiko (mlx)" if not fake else "FakeMoshi",
            "quant": moshi_quant(moshi),
            "fake": fake,
            "runs_per_phrase": runs,
            "run_timeout_ms": timeout_ms,
            "zero": "file_end" if zero_at_file_end else "speech_end",
        },
        "phrases": [],
        "runs": [],
        "summary": {},
    }

    all_runs: list[dict] = []
    for phrase in manifest["phrases"]:
        audio = read_wav(fixtures_dir / f"{phrase['id']}.wav")
        speech_end = None if zero_at_file_end else phrase.get("speech_end_ms")
        approx = speech_end is None
        if approx:
            # аннотации нет или её отключили флагом: ноль шкалы — конец файла,
            # прогоны помечаются approx_zero
            speech_end = len(audio) / SAMPLE_RATE * 1000
        # read_wav отдаёт float32 [-1, 1], модель ждёт int16: без перевода
        # resample обрезал бы каждый сэмпл до нуля, и вход стал бы тишиной
        pcm16 = (audio * 32767).astype(np.int16)
        frames = to_frames(resample(pcm16, SAMPLE_RATE, MOSHI_SAMPLE_RATE))
        print(f"{phrase['id']}: «{phrase['text']}» — {runs} прогонов...")
        if approx:
            print("  ноль шкалы — конец файла, прогоны помечены approx_zero")
        projection = ""
        for i in range(runs):
            events, pacing_ok = collect_run(moshi, frames, timeout_ms)
            phases = compute_native_phases(events, speech_end)
            collapsed = phases["native_first_audio"] is None
            run_doc = {
                "phrase_id": phrase["id"],
                "run": i + 1,
                "phases": phases,
                "collapsed": collapsed,
                "pacing_ok": pacing_ok,
                "approx_zero": approx,
                "n_events": len(events),
            }
            doc["runs"].append(run_doc)
            if not (collapsed or not pacing_ok):
                all_runs.append(phases)
            first_audio = phases["native_first_audio"]
            mark = (
                "collapsed"
                if collapsed
                else (
                    f"first_audio={first_audio} мс" if first_audio is not None else "—"
                )
            )
            print(f"  прогон {i + 1}: {mark}, событий {len(events)}")
        projection = " ".join(
            str(e[1]).strip() for e in events if e[0] == "text" and str(e[1]).strip()
        )
        doc["phrases"].append(
            {
                "id": phrase["id"],
                "expected": phrase["text"],
                "projection": projection,
                "approx_zero": approx,
            }
        )

    doc["summary"] = summarize(all_runs)
    return doc


def moshi_quant(moshi: FakeMoshi | MoshiVoice) -> str:
    return getattr(moshi, "quant", None) or env("MOSHI_QUANT", "q4")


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


def summarize(runs: list[dict]) -> dict:
    """Прогоны (только чистые) → фаза × mean × p50 × p95; collapsed-фазы
    в перцентили не попадают, их доля считается отдельно."""
    summary: dict = {"n_clean_runs": len(runs)}
    for phase in NATIVE_PHASES:
        values = sorted(r[phase] for r in runs if r[phase] is not None)
        if values:
            summary[phase] = {
                "mean": round(sum(values) / len(values), 1),
                "p50": round(percentile(values, 0.50), 1),
                "p95": round(percentile(values, 0.95), 1),
            }
        else:
            summary[phase] = {"mean": None, "p50": None, "p95": None}
    return summary


def zero_label(phrases: list[dict]) -> str:
    """Подпись нуля шкалы для заголовка сводки."""
    approx = [p.get("approx_zero") for p in phrases]
    if not any(approx):
        return "конец речи"
    if all(approx):
        return "конец файла"
    return "конец речи, у части фраз конец файла"


def print_table(summary: dict, zero: str = "конец речи") -> None:
    print(f"\nБюджет native-модели (ноль шкалы — {zero}):")
    header = f"  {'фаза':<24}{'среднее':>10}{'p50':>10}{'p95':>10}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for phase in NATIVE_PHASES:
        s = summary[phase]
        mark = "  ← первый звук" if phase == "native_first_audio" else ""
        if s["mean"] is None:
            print(f"  {phase:<24}{'—':>10}{'—':>10}{'—':>10}{mark}")
            continue
        print(
            f"  {phase:<24}{s['mean']:>9.0f} мс{s['p50']:>9.0f} мс"
            f"{s['p95']:>9.0f} мс{mark}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="бюджет native-модели против каскада")
    parser.add_argument("--fixtures", default="fixtures")
    parser.add_argument("--runs", type=int, default=3, help="прогонов на фразу")
    parser.add_argument(
        "--timeout",
        type=float,
        default=RUN_TIMEOUT_MS / 1000,
        help="таймаут хода, с (превышение = collapsed)",
    )
    parser.add_argument(
        "--zero",
        choices=["speech-end", "file-end"],
        default="speech-end",
        help="ноль шкалы: speech_end_ms из manifest или конец файла",
    )
    parser.add_argument("--out", default="s2s-moshi.json")
    args = parser.parse_args()

    doc = measure(
        Path(args.fixtures),
        args.runs,
        args.timeout * 1000,
        zero_at_file_end=args.zero == "file-end",
    )
    Path(args.out).write_text(
        json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print_table(doc["summary"], zero_label(doc["phrases"]))
    print(f"\nартефакт: {args.out} (схема {SCHEMA})")


if __name__ == "__main__":
    main()
