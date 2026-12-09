"""Домен «распознавание речи», реализация faster-whisper
(CTranslate2), int8 на CPU.

Тот же Whisper, пересобранный на CTranslate2 — заметно легче оригинала;
int8-квантование позволяет жить на CPU без GPU.
"""

from __future__ import annotations

import numpy as np


class Transcriber:
    """faster-whisper: beam_size=1 — жадное распознавание: латентность
    важнее доли процента точности. initial_prompt — подсказка со словами
    предметной области: термины и имена, которые модель иначе исказит."""

    def __init__(
        self,
        size: str = "base",
        compute_type: str = "int8",
        device: str = "cpu",
        initial_prompt: str = "",
    ) -> None:
        from faster_whisper import WhisperModel

        self.size = size
        self.compute_type = compute_type
        self.model = WhisperModel(size, device=device, compute_type=compute_type)
        self.initial_prompt = initial_prompt

    def transcribe(self, audio: np.ndarray) -> str:
        # язык фиксируем: автоопределение на короткой фразе тратит время
        # и регулярно ошибается
        kwargs = {"language": "ru", "beam_size": 1}
        if self.initial_prompt:
            kwargs["initial_prompt"] = self.initial_prompt
        segments, _info = self.model.transcribe(audio, **kwargs)
        return "".join(seg.text for seg in segments).strip()
