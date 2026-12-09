"""FakeMoshi: скриптовый дубль native-модели на контракте MoshiVoice.

Зачем: smoke и замер инфраструктуры не должны требовать ни 4,5 ГБ весов,
ни Apple Silicon. FakeMoshi держит тот же контракт (start_run / push /
end_input / poll) и разыгрывает сценарий по wall-clock-часам:

- «угу» — канальная реплика в середине речи пользователя;
- ответ начинается через answer_start_ms после конца входа;
- аудио ответа — синусоида (заведомо не тишина для RMS-порога);
- текстовая проекция — слова ответа, по слову на кадр (80 мс).

Сценарий — dataclass FakeScript: тесты подставляют свой, замер —
банковский ответ по умолчанию.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from src.blocks.s2s.resample import FRAME_MS, FRAME_SAMPLES


@dataclass
class FakeScript:
    """Сценарий одного хода FakeMoshi (миллисекунды — от старта хода)."""

    backchannel: str = "угу "            # канальная реплика в середине входа
    backchannel_ms: float = 150.0        # момент реплики от первого кадра входа
    answer_text: str = "Ваш баланс двадцать пять тысяч четыреста рублей."
    answer_start_ms: float = 350.0       # от конца входа (end_input)
    answer_ms: float = 600.0             # длительность аудио ответа
    token_step_ms: float = 80.0          # шаг текстовой проекции


class FakeMoshi:
    """Тот же контракт, что у MoshiVoice; веса и Apple Silicon не нужны."""

    def __init__(self, script: FakeScript | None = None):
        self.script = script or FakeScript()
        self._events: list[tuple[str, object, float]] = []
        self._due: list[tuple[float, tuple[str, object]]] = []
        self._t0 = 0.0
        self._input_started = False
        self._input_ended = False

    def start_run(self, max_seconds: float = 12.0) -> None:
        """Свежий ход: контекст не переносится между прогонами."""
        self._events = []
        self._due = []
        self._t0 = time.perf_counter()
        self._input_started = False
        self._input_ended = False

    def _now(self) -> float:
        return (time.perf_counter() - self._t0) * 1000

    def push(self, frame: np.ndarray) -> None:
        assert len(frame) == FRAME_SAMPLES, f"нужен кадр {FRAME_SAMPLES} сэмплов"
        if not self._input_started:
            self._input_started = True
            t_bc = self._now() + self.script.backchannel_ms
            self._due.append((t_bc, ("text", self.script.backchannel)))

    def end_input(self) -> None:
        """Вход исчерпан: планируем ответ от этого момента."""
        if self._input_ended:
            return
        self._input_ended = True
        t0 = self._now() + self.script.answer_start_ms
        # аудио: синусоида 220 Гц — RMS ~0.07, порог «не тишина» 0.002 проходит
        n_frames = max(1, int(round(self.script.answer_ms / FRAME_MS)))
        for i in range(n_frames):
            t_axis = np.arange(FRAME_SAMPLES) / 24000
            phase = i * FRAME_MS / 1000
            sine = 0.1 * np.sin(2 * np.pi * 220 * (t_axis + phase))
            pcm = (sine * 32767).astype(np.int16)
            self._due.append((t0 + i * FRAME_MS, ("audio", pcm)))
        pieces = [p + " " for p in self.script.answer_text.split(" ")]
        for i, piece in enumerate(pieces):
            self._due.append((t0 + i * self.script.token_step_ms,
                              ("text", piece)))

    def poll(self) -> list[tuple[str, object, float]]:
        """Забирает события, время которых пришло: (kind, payload, t_rel_ms)."""
        now = self._now()
        ready, waiting = [], []
        for t, event in self._due:
            (ready if t <= now else waiting).append((t, event))
        self._due = waiting
        ready.sort(key=lambda e: e[0])
        out = [(kind, payload, round(t, 1)) for t, (kind, payload) in ready]
        self._events.extend(out)
        return out

    @property
    def done(self) -> bool:
        """Ответ доставлен: вход закончился, расписание разыграно."""
        return self._input_ended and not self._due

    @property
    def events(self) -> list[tuple[str, object, float]]:
        """Все события хода с отметками времени — для проверок и отладки."""
        return list(self._events)
