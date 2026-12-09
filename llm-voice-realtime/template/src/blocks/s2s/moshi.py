"""Домен «native-модель», реализация Moshi (Kyutai) на mlx.

Moshi — полнодуплексная speech-to-speech модель: слушает и говорит
одним потоком, решения «фраза закончена» у неё нет — есть непрерывная
генерация аудио-кадров (12,5 кадров/с) с параллельным текстовым потоком
(«внутренний монолог»). Обёртка прячет вендорный API за контрактом:

  start_run() — свежая сессия (контекст между прогонами не переносится);
  push(frame) — кадр 1920 сэмплов int16 @ 24 кГц (80 мс входа);
  end_input() — вход исчерпан (фикстура кончилась);
  poll()      — накопившиеся события: ("audio", pcm @24к, t_rel_ms) и
                ("text", слово проекции, t_rel_ms);
  done        — ответ закончился (2 с тишины после первого звука).
"""

from __future__ import annotations

import numpy as np

from src.blocks.s2s.resample import FRAME_MS, FRAME_SAMPLES

REPOS = {"q4": "kyutai/moshiko-mlx-q4", "q8": "kyutai/moshiko-mlx-q8"}

RMS_SILENCE = 0.002     # кадр тише этого RMS — тишина (граница «модель замолчала»)
SILENCE_END_MS = 2000   # столько тишины после первого звука — ответ закончен


class MoshiVoice:
    """TODO(шаг 2): живая Moshi на mlx — загрузка весов и контракт хода.

    1. в __init__: скачайте веса (REPOS по кванту), соберите модель из
       moshi_mlx (LmConfig → Lm → квантование по имени файла весов →
       load_weights), текстовый токенизатор (sentencepiece) и аудио
       кодек (rustymimi); сделайте warmup — первый шаг на холодных
       путях Metal на порядки дороже;
    2. start_run: свежий LmGen (контекст не переносится), сэмплеры
       top_k 25/250, temp из аргумента; ноль часов — perf_counter;
    3. push: encode_step кадра → step модели → текстовый токен (0 и 3 —
       служебные, пропускайте) и last_audio_tokens → decode_step;
       каждое событие — в буфер с t_rel от старта хода;
    4. тишина: аудио-кадры с RMS > RMS_SILENCE сбрасывают счётчик
       тишины; 2 с тишины после первого звука — done;
    5. poll отдаёт накопившиеся события, done — флаг конца ответа.

    Пока не заполнено — живой стенд недоступен: замер идёт на FakeMoshi
    (MOSHI_FAKE=1, тот же контракт), код замера не меняется.
    """

    def __init__(self, quant: str = "q4", temp: float = 0.8):
        if quant not in REPOS:
            raise ValueError(f"квант {quant!r} неизвестен, доступны: {', '.join(REPOS)}")
        raise NotImplementedError("TODO(шаг 2): загрузка весов и модель Moshi")

    def start_run(self, max_seconds: float = 12.0) -> None:
        raise NotImplementedError("TODO(шаг 2): свежая сессия LmGen")

    def push(self, frame: np.ndarray) -> None:
        assert len(frame) == FRAME_SAMPLES, f"нужен кадр {FRAME_SAMPLES} сэмплов"
        raise NotImplementedError("TODO(шаг 2): encode → step → decode, события")

    def end_input(self) -> None:
        """Живая модель full-duplex: конец входа для неё не событие."""

    def poll(self) -> list[tuple[str, object, float]]:
        raise NotImplementedError("TODO(шаг 2): отдать накопившиеся события")

    @property
    def done(self) -> bool:
        raise NotImplementedError("TODO(шаг 2): конец ответа — 2 с тишины")
