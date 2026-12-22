"""Запись фаз: хронометраж одного хода конвейера.

Главный артефакт занятия — бюджет фаз: латентность всего хода
раскладывается на именованные фазы (PhaseRun), а не оценивается на глаз.
"""

from __future__ import annotations

import dataclasses

import numpy as np


@dataclasses.dataclass
class PhaseRun:
    """Хронометраж одного хода.

    Ноль шкалы — момент решения «фраза закончена» (VAD дождался тишины).
    Пауза тишины до этого решения — отдельное число vad_tail_ms: конвейер
    не мог стартовать раньше, и в ощущаемой латентности она считается.
    «Конец речи пользователя» = ноль минус vad_tail_ms; главная метрика
    first_audio = vad_tail_ms + всё, что после решения.
    """

    phrase_id: str = ""
    vad_tail_ms: float = 0.0    # пауза тишины до решения «фраза закончена»
    events: dict = dataclasses.field(default_factory=dict)   # имя -> мс от решения
    synth_work_ms: float = 0.0   # суммарное чистое время работы синтезатора
    text_in: str = ""
    text_out: str = ""
    n_sentences: int = 0
    answer_pcm: np.ndarray | None = None       # ответ голосом (int16 PCM)
    answer_ms: float = 0.0                     # длительность ответа в мс

    def mark(self, name: str, t_rel_ms: float) -> None:
        # setdefault: при повторе имени остаётся первая метка
        self.events.setdefault(name, round(t_rel_ms, 1))

    # --- фазы, собранные из событий ---
    def phases(self) -> dict:
        e = self.events
        asr_done = e.get("asr_done", 0)

        def span(start_key: str, end_key: str) -> float | None:
            if start_key not in e or end_key not in e:
                return None  # фазы не было (нет сервера или ответа)
            return round(e[end_key] - e[start_key], 1)

        # без звука ответа нет ни первого звука, ни работы синтезатора
        audio = e.get("sentence_1_audio")
        first_audio = None if audio is None else round(self.vad_tail_ms + audio, 1)
        tts_full = None if audio is None else round(self.synth_work_ms, 1)

        return {
            "vad_tail": round(self.vad_tail_ms, 1),
            "asr": round(asr_done, 1),
            "llm_ttft": span("asr_done", "llm_first_token"),
            "llm_first_sentence": span("asr_done", "sentence_1"),
            "tts_first_chunk": span("sentence_1", "sentence_1_audio"),
            # главная метрика UX: конец речи пользователя → первый звук ответа
            "first_audio": first_audio,
            "llm_full": span("asr_done", "llm_done"),
            "tts_full": tts_full,
        }

    def table(self) -> str:
        ph = self.phases()
        rows = [
            ("vad_tail", "пауза тишины до решения «фраза закончена»"),
            ("asr", "распознавание финального отрезка"),
            ("llm_ttft", "LLM: промпт → первый токен"),
            ("llm_first_sentence", "LLM: до конца первого предложения"),
            ("tts_first_chunk", "синтез: первый текст → первое аудио"),
            ("first_audio", "ИТОГ: конец речи → первый звук ответа"),
            ("llm_full", "LLM: полный ответ"),
            ("tts_full", "синтез: чистая работа синтезатора"),
        ]
        w = max(len(r[0]) for r in rows)
        lines = []
        for name, comment in rows:
            ms = ph[name]
            value = f"{'нет':>8}   " if ms is None else f"{ms:>8.1f} мс"
            lines.append(f"  {name:<{w}}  {value}   {comment}")
        lines.append(f"  {'ответ':<{w}}  {self.answer_ms:>8.1f} мс   "
                     f"{self.n_sentences} предлож., распознано: «{self.text_in}»")
        return "\n".join(lines)
