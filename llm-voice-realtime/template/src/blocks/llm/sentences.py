"""Разбор потока токенов на предложения.

Голосу не нужно ждать полного ответа: первое предложение уже можно
синтезировать, пока модель пишет второе. Этот модуль — та деталь,
которая превращает streaming в конвейер.
"""

from __future__ import annotations

from typing import Iterator

SENTENCE_END = ".!?…"


def iter_sentences(deltas: Iterator[str], min_chars: int = 10) -> Iterator[str]:
    """Лепит поток токенов в предложения по знакам конца. Голосу не нужно
    ждать полного ответа: первое предложение уже можно синтезировать,
    пока модель пишет второе."""
    buf = ""
    for delta in deltas:
        buf += delta
        while True:
            # ищем самый ранний знак конца в буфере — граница предложения
            idx = -1
            for ch in SENTENCE_END:
                pos = buf.find(ch)
                if pos >= 0 and (idx < 0 or pos < idx):
                    idx = pos
            if idx < 0:
                break   # целого предложения ещё нет — ждём следующие токены
            # откусываем предложение вместе со знаком конца
            candidate, buf = buf[:idx + 1], buf[idx + 1:]
            text = candidate.strip()
            if len(text) >= min_chars:
                yield text
            elif text:
                # обрывки («У.», «А.») синтезатору не нужны; возвращаем их
                # в буфер: возможно, это начало длинного предложения
                # («т. е.», инициалы), а не отдельная фраза
                buf = text + " " + buf
                break
    tail = buf.strip()
    if tail:
        yield tail
