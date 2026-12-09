"""Разбор потока токенов на предложения.

Голосу не нужно ждать полного ответа: первое предложение уже можно
синтезировать, пока модель пишет второе. Этот модуль — та деталь,
которая превращает streaming в конвейер.
"""

from collections.abc import Iterator

SENTENCE_END = ".!?…"


def _find_end(buf: str, start: int) -> int:
    """Позиция самого раннего знака конца в buf[start:], иначе -1."""
    positions = [buf.find(ch, start) for ch in SENTENCE_END]
    return min((pos for pos in positions if pos >= 0), default=-1)


def _is_end(buf: str, idx: int) -> bool | None:
    """Заканчивает ли знак buf[idx] предложение; None — решит следующая дельта.

    Точка не конец, если стоит между цифрами («12.12», «3.5») или после
    однобуквенного сокращения перед строчной буквой («т. е.», «и т. п.
    дальше»). Остальные знаки конца и точка после обычного слова режут
    сразу, без ожидания.
    """
    if buf[idx] != ".":
        return True
    prev = buf[idx - 1] if idx > 0 else ""
    # однобуквенное слово перед точкой: «т.», «е.», «г.»
    one_letter = prev.isalpha() and (idx < 2 or not buf[idx - 2].isalpha())
    if not (prev.isdigit() or one_letter):
        return True
    after = buf[idx + 1 :]
    if not after.strip():
        return None  # следующий символ ещё не пришёл
    if prev.isdigit():
        return not after[0].isdigit()
    return not after.lstrip()[0].islower()


def iter_sentences(deltas: Iterator[str], min_chars: int = 10) -> Iterator[str]:
    """Лепит поток токенов в предложения по знакам конца. Голосу не нужно
    ждать полного ответа: первое предложение уже можно синтезировать,
    пока модель пишет второе."""
    buf = ""
    # Откуда искать следующий знак конца. Короткий обрывок в начале
    # буфера («Да.», инициалы) не режется отдельно, поиск идёт дальше,
    # и обрывок уходит в синтез вместе со следующим предложением.
    # Точка внутри даты или сокращения («12.12», «т. е.») концом не
    # считается вовсе.
    search_from = 0
    for delta in deltas:
        buf += delta
        while (idx := _find_end(buf, search_from)) >= 0:
            is_end = _is_end(buf, idx)
            if is_end is None:
                break  # ждём следующую дельту, поиск начнётся с той же точки
            text = buf[: idx + 1].strip()
            if not is_end or len(text) < min_chars:
                search_from = idx + 1
                continue
            yield text
            buf = buf[idx + 1 :]
            search_from = 0
    tail = buf.strip()
    if tail:
        yield tail
