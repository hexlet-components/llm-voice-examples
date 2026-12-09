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

Загрузка повторяет moshi_mlx.local и moshi_mlx.run_inference из
kyutai-labs/moshi: у репозиториев moshiko-mlx нет config.json, поэтому
конфиг берётся из models.config_v0_1(), а квант определяется по имени
файла весов (.q4 — 4 бита, группа 32; .q8 — 8 бит, группа 64).
"""

from __future__ import annotations

import time

import numpy as np

from src.blocks.s2s.resample import FRAME_MS, FRAME_SAMPLES

REPOS = {"q4": "kyutai/moshiko-mlx-q4", "q8": "kyutai/moshiko-mlx-q8"}
WEIGHTS = {"q4": "model.q4.safetensors", "q8": "model.q8.safetensors"}
TEXT_TOKENIZER = "tokenizer_spm_32k_3.model"
MIMI_WEIGHTS = "tokenizer-e351c8d8-checkpoint125.safetensors"

RMS_SILENCE = 0.002  # кадр тише этого RMS — тишина (граница «модель замолчала»)
SILENCE_END_MS = 2000  # столько тишины после первого звука — ответ закончен
TEXT_SPECIAL = (0, 3)  # служебные текстовые токены: пауза и паддинг, не слова
STEPS_MARGIN = 25  # запас шагов LmGen сверх max_seconds (2 с)

Event = tuple[str, object, float]


def _rms(pcm: np.ndarray) -> float:
    """RMS кадра float32 в [-1, 1]."""
    return float(np.sqrt(np.mean(pcm.astype(np.float64) ** 2))) if len(pcm) else 0.0


class MoshiVoice:
    """Живая Moshi на mlx за контрактом start_run / push / end_input / poll.

    Модель шагает только тогда, когда получает кадр входа. Пока идёт
    фикстура, кадры даёт push; после end_input микрофон «молчит», и
    poll сам подаёт кадры тишины в реальном темпе, чтобы модель могла
    договорить ответ. Время событий — от start_run, по perf_counter.
    """

    def __init__(self, quant: str = "q4", temp: float = 0.8) -> None:
        if quant not in REPOS:
            known = ", ".join(REPOS)
            raise ValueError(f"квант {quant!r} неизвестен, доступны: {known}")
        # импорт внутри: на машине без Apple Silicon пакет не ставится,
        # а FakeMoshi и остальной стенд должны работать
        import mlx.core as mx
        import mlx.nn as nn
        import rustymimi
        import sentencepiece
        from huggingface_hub import hf_hub_download
        from moshi_mlx import models, utils

        self.quant = quant
        self.temp = temp
        self._mx = mx
        self._models = models
        self._utils = utils

        repo = REPOS[quant]
        model_file = hf_hub_download(repo, WEIGHTS[quant])
        tokenizer_file = hf_hub_download(repo, TEXT_TOKENIZER)
        mimi_file = hf_hub_download(repo, MIMI_WEIGHTS)

        mx.random.seed(299792458)
        config = models.config_v0_1()
        model = models.Lm(config)
        model.set_dtype(mx.bfloat16)
        # квант по имени файла: структура слоёв должна совпасть с весами до загрузки
        if model_file.endswith(".q4.safetensors"):
            nn.quantize(model, bits=4, group_size=32)
        elif model_file.endswith(".q8.safetensors"):
            nn.quantize(model, bits=8, group_size=64)
        model.load_weights(model_file, strict=True)
        self._model = model
        provider = model.condition_provider  # у moshiko условий нет, ct = None
        self._ct = None
        if provider is not None:
            self._ct = provider.condition_tensor("description", "very_good")

        self._text_tokenizer = sentencepiece.SentencePieceProcessor(tokenizer_file)
        self._other_codebooks = config.other_codebooks
        self._mimi = rustymimi.Tokenizer(
            mimi_file,
            num_codebooks=max(config.generated_codebooks, config.other_codebooks),
        )

        # первый шаг на холодных путях Metal на порядки дороже — греем вне зачёта
        model.warmup(self._ct)
        self._gen = None
        self._reset_run_state()

    def _reset_run_state(self) -> None:
        self._t0 = time.perf_counter()
        self._events: list[Event] = []
        self._pending: list[Event] = []
        self._frames = 0  # кадров входа подано (push и тишина после end_input)
        self._steps = 0
        self._max_steps = 0
        self._input_ended = False
        self._first_audio_ms: float | None = None
        self._silence_ms = 0.0
        self._done = False

    def _now(self) -> float:
        return (time.perf_counter() - self._t0) * 1000

    def start_run(self, max_seconds: float = 12.0) -> None:
        """Свежая сессия: новый LmGen, сброшенные кэши модели и кодека."""
        for cache in self._model.transformer_cache:
            cache.reset()
        self._mimi.reset()
        max_steps = int(max_seconds * 1000 / FRAME_MS) + STEPS_MARGIN
        self._gen = self._models.LmGen(
            model=self._model,
            max_steps=max_steps,
            text_sampler=self._utils.Sampler(top_k=25, temp=self.temp),
            audio_sampler=self._utils.Sampler(top_k=250, temp=self.temp),
            check=False,
        )
        self._reset_run_state()
        self._max_steps = max_steps

    def _step(self, frame: np.ndarray) -> None:
        """Один кадр: encode_step → step модели → decode_step, события в буфер."""
        if self._gen is None:
            raise RuntimeError("сначала start_run()")
        if self._steps >= self._max_steps:
            self._done = True  # LmGen дальше шагать не даст
            return
        self._frames += 1
        pcm = (frame.astype(np.float32) / 32768.0)[None, None, :]
        codes = self._mimi.encode_step(pcm)
        if codes is None:
            return
        other = self._mx.array(codes).transpose(0, 2, 1)[:, :, : self._other_codebooks]
        text_token = self._gen.step(other[0], self._ct)[0].item()
        self._steps += 1
        if text_token not in TEXT_SPECIAL:
            piece = self._text_tokenizer.id_to_piece(text_token).replace("▁", " ")
            self._pending.append(("text", piece, round(self._now(), 1)))

        self._decode_audio()

    def _decode_audio(self) -> None:
        """Аудио-токены модели → кадр 80 мс int16 @ 24 кГц."""
        audio_tokens = self._gen.last_audio_tokens()
        if audio_tokens is None:  # первые шаги: акустическая задержка модели
            return
        codes_out = np.array(audio_tokens[:, :, None]).astype(np.uint32)
        out = self._mimi.decode_step(codes_out)
        if out is None:
            return
        out = np.asarray(out, dtype=np.float32)[0, 0]
        t_rel = round(self._now(), 1)
        pcm16 = (np.clip(out, -1, 1) * 32767).astype(np.int16)
        self._pending.append(("audio", pcm16, t_rel))
        self._track_silence(out, t_rel)

    def _track_silence(self, out: np.ndarray, t_rel: float) -> None:
        """Конец ответа: SILENCE_END_MS тишины подряд после первого звука."""
        if _rms(out) > RMS_SILENCE:
            if self._first_audio_ms is None:
                self._first_audio_ms = t_rel
            self._silence_ms = 0.0
        elif self._first_audio_ms is not None:
            self._silence_ms += FRAME_MS
            if self._silence_ms >= SILENCE_END_MS:
                self._done = True

    def push(self, frame: np.ndarray) -> None:
        assert len(frame) == FRAME_SAMPLES, f"нужен кадр {FRAME_SAMPLES} сэмплов"
        self._step(frame)

    def end_input(self) -> None:
        """Фикстура кончилась: дальше «микрофон» подаёт тишину в реальном темпе."""
        self._input_ended = True

    def _feed_silence(self) -> None:
        """Догоняем стенные часы кадрами тишины: модель шагает раз в 80 мс."""
        due = int(self._now() // FRAME_MS)
        silence = np.zeros(FRAME_SAMPLES, dtype=np.int16)
        while self._frames < due and not self._done:
            self._step(silence)

    def poll(self) -> list[Event]:
        """Забирает события, накопленные с прошлого вызова."""
        if self._input_ended and not self._done:
            self._feed_silence()
        out, self._pending = self._pending, []
        self._events.extend(out)
        return out

    @property
    def done(self) -> bool:
        return self._done

    @property
    def events(self) -> list[Event]:
        """Все события хода с отметками времени — для проверок и отладки."""
        return list(self._events)
