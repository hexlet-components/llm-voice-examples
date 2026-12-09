"""Домен «детекция речи», реализация silero-vad: крошечная модель
(~1 МБ) на torch.

Не «найти речь», а решить: фраза закончилась или это пауза внутри
мысли. Это решение — самая дешёвая регулировка латентности всего
конвейера: порог тишины платит непосредственно в first_audio.
"""

from __future__ import annotations

import numpy as np

from src.core.audio import SAMPLE_RATE, VAD_CHUNK


class VadSegmenter:
    """Вырезает utterance из потока: речь от первого кадра с речью до
    silence_ms подряд тишины. Порог тишины — прямая плата латентностью:
    решением «человек закончил» живёт весь конвейер."""

    def __init__(self, silence_ms: int = 700, threshold: float = 0.5):
        from silero_vad import load_silero_vad
        self.model = load_silero_vad()
        self.silence_ms = silence_ms
        self.threshold = threshold
        self.reset()

    def reset(self) -> None:
        self._buf: list[np.ndarray] = []
        self._in_speech = False
        self._silence_ms_run = 0.0

    def push(self, chunk: np.ndarray) -> np.ndarray | None:
        """Принимает 512 сэмплов float32 @16 кГц; возвращает utterance
        (float32), когда речь закончилась, или None.

        TODO(шаг 3): логика «речь началась → речь закончилась».
          1. prob — вероятность речи на кадре:
             float(self.model(torch.from_numpy(chunk), SAMPLE_RATE)) в torch.no_grad()
          2. речи ещё нет: если prob >= self.threshold — речь началась,
             запомните этот кадр (self._buf = [chunk])
          3. речь идёт: копите кадры в self._buf; тишина подряд суммируется
             (len(chunk) / SAMPLE_RATE * 1000 мс на кадр) и сбрасывается речью
          4. накопили self.silence_ms тишины — вернуть np.concatenate(self._buf)
             и вызвать self.reset()
        Пока не заполнено — фраза отдаётся целиком в конце файла: контур
        работает, но решение «фраза закончена» принимается только по факту
        конца записи, и пауза тишины в бюджете не видна.
        """
        import torch
        with torch.no_grad():
            prob = float(self.model(torch.from_numpy(chunk), SAMPLE_RATE))
        del prob  # TODO(шаг 3): используйте prob в логике выше
        self._buf.append(chunk)   # заглушка: копим всё, решение в flush
        self._in_speech = True
        return None

    def flush(self) -> np.ndarray | None:
        """Конец ввода: вернуть недозакрытый utterance, если речь была."""
        if self._in_speech and self._buf:
            utterance = np.concatenate(self._buf)
            self.reset()
            return utterance
        return None


def segment_file(vad: VadSegmenter, audio: np.ndarray) -> tuple[np.ndarray, float]:
    """Прогоняет WAV через VAD; возвращает utterance и паузу тишины (мс),
    которую конвейер досидел до решения «фраза закончена». У закрытой
    VAD'ом фразы это ровно порог silence_ms — решённая пауза и есть цена."""
    # файл режется на те же окна по 512 сэмплов, что подаёт микрофон:
    # файл-режим и живой идут через один и тот же VAD-код
    for i in range(0, len(audio) - VAD_CHUNK + 1, VAD_CHUNK):
        out = vad.push(audio[i:i + VAD_CHUNK])
        if out is not None:
            return out, float(vad.silence_ms)
    utterance = vad.flush()
    if utterance is None:
        raise ValueError("речи в файле не нашлось")
    return utterance, float(vad.silence_ms)
