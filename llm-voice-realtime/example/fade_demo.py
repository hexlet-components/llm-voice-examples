"""Обрезка ответа при перебивании: резкий срез против затухания.

Запись из fixtures/ играет роль ответа ассистента. Пользователь перебивает
его на отметке CUT_MS, и скрипт обрезает ответ двумя способами:
резко на отметке и с линейным затуханием длиной FADE_MS после неё.
Оба варианта сохраняются в out/ для сравнения на слух, а в консоль
выводятся длина затухания и скачок сэмпла на стыке со следующей тишиной.
Последняя строка повторяет резкий срез для перебивания в любой момент речи
с шагом 10 мс, потому что скачок зависит от того, куда попал срез.

  python fade_demo.py
"""

from pathlib import Path

import numpy as np
import soundfile as sf

from src.blocks.s2s.resample import MOSHI_SAMPLE_RATE, resample

ANSWER = "fixtures/phrase_3.wav"
CUT_MS = 1800  # момент, когда детектор услышал речь пользователя
FADE_MS = 30  # длина затухания
SPEECH_MS = (700, 3700)  # где в записи звучит речь
TAIL_MS = 300  # тишина после ответа, на её фоне щелчок слышен лучше
FULL_SCALE = 32768  # модуль самого большого значения int16


def stop_hard(pcm: np.ndarray, cut: int) -> np.ndarray:
    """Ответ обрывается на сэмпле cut."""
    return pcm[:cut]


def stop_with_fade(pcm: np.ndarray, cut: int, fade: int) -> np.ndarray:
    """После сэмпла cut звучат ещё fade сэмплов, громкость падает до нуля."""
    tail = pcm[cut : cut + fade].astype(np.float64)
    gain = np.linspace(1.0, 0.0, len(tail))
    return np.concatenate([pcm[:cut], (tail * gain).astype(np.int16)])


def junction_jump(pcm: np.ndarray) -> int:
    """Скачок на стыке: после последнего сэмпла ответа идёт тишина, то есть ноль."""
    return abs(int(pcm[-1]))


def save(path: Path, pcm: np.ndarray, rate: int) -> None:
    silence = np.zeros(int(rate * TAIL_MS / 1000), dtype=np.int16)
    sf.write(path, np.concatenate([pcm, silence]), rate, subtype="PCM_16")


def main() -> None:
    pcm_16k, rate = sf.read(ANSWER, dtype="int16")
    # ответ контур играет в 24 кГц, как синтезатор и native-модель
    pcm = resample(pcm_16k, rate, MOSHI_SAMPLE_RATE)
    rate = MOSHI_SAMPLE_RATE
    cut = rate * CUT_MS // 1000
    fade = rate * FADE_MS // 1000

    # самый большой шаг между соседними сэмплами во всей записи
    speech_step = int(np.abs(np.diff(pcm.astype(np.int32))).max())
    print(f"шаг между соседними сэмплами в речи, максимум {speech_step}")

    out = Path("out")
    out.mkdir(exist_ok=True)
    variants = {
        "cut_hard.wav": stop_hard(pcm, cut),
        "cut_fade.wav": stop_with_fade(pcm, cut, fade),
    }
    for name, stopped in variants.items():
        save(out / name, stopped, rate)
        jump = junction_jump(stopped)
        print(
            f"{name}: конец на {len(stopped) / rate * 1000:.0f} мс, "
            f"затухание {len(stopped) - cut} сэмплов "
            f"({(len(stopped) - cut) / rate * 1000:.0f} мс), "
            f"скачок на стыке {jump} ({jump / FULL_SCALE:.1%} шкалы)"
        )

    start, end = (rate * ms // 1000 for ms in SPEECH_MS)
    jumps = [junction_jump(stop_hard(pcm, c)) for c in range(start, end, rate // 100)]
    louder = sum(jump > speech_step for jump in jumps)
    print(
        f"резкий срез в {len(jumps)} точках речи: скачок до {max(jumps)}, "
        f"больше шага речи в {louder} точках"
    )


if __name__ == "__main__":
    main()
