"""Нормализация текста для синтеза: больное место русских TTS.

«1000 ₽» синтезатор читает человеческим голосом только если ему это
написать словами. Это демонстрация класса проблем на правилах, а не
прод-нормализатор: в проде берут библиотеку (num2words умеет русский
с падежами) или пишут правила домена — валюта, номера карт, аббревиатуры.
"""

from __future__ import annotations

import re

# Аббревиатуры, которые читаются по буквам или как слова
ABBREVIATIONS = {
    "МФЦ": "эм эф це",
    "СМС": "эс эм эс",
    "ТЦ": "тэ це",
    "ЖК": "жэ ка",
    "ООО": "о о о",
    "ПИН": "пин",
    "ДТП": "д т п",
}

_ONES = {1: "один", 2: "два", 3: "три", 4: "четыре", 5: "пять",
         6: "шесть", 7: "семь", 8: "восемь", 9: "девять"}
_FEMININE = {1: "одна", 2: "две"}
_TEENS = {10: "десять", 11: "одиннадцать", 12: "двенадцать", 13: "тринадцать",
          14: "четырнадцать", 15: "пятнадцать", 16: "шестнадцать",
          17: "семнадцать", 18: "восемнадцать", 19: "девятнадцать"}
_TENS = {2: "двадцать", 3: "тридцать", 4: "сорок", 5: "пятьдесят",
         6: "шестьдесят", 7: "семьдесят", 8: "восемьдесят", 9: "девяносто"}
_HUNDREDS = {1: "сто", 2: "двести", 3: "триста", 4: "четыреста", 5: "пятьсот",
             6: "шестьсот", 7: "семьсот", 8: "восемьсот", 9: "девятьсот"}


def _below_thousand(n: int, feminine: bool = False) -> str:
    words = []
    hundreds, rest = divmod(n, 100)
    if hundreds:
        words.append(_HUNDREDS[hundreds])
    if 10 <= rest < 20:
        words.append(_TEENS[rest])
    else:
        tens, ones = divmod(rest, 10)
        if tens >= 2:
            words.append(_TENS[tens])
        if ones:
            if feminine and ones in _FEMININE:
                words.append(_FEMININE[ones])
            else:
                words.append(_ONES[ones])
    return " ".join(words)


def plural(n: int, one: str, few: str, many: str) -> str:
    """Русская числовая форма: 1 рубль, 2 рубля, 5 рублей, 11 рублей."""
    if n % 100 in (11, 12, 13, 14):
        return many
    m = n % 10
    if m == 1:
        return one
    if 2 <= m <= 4:
        return few
    return many


def int_to_words(n: int) -> str:
    """Число словами, 0..999 999. Род — мужской (один рубль) и женский
    для тысяч (одна тысяча) — handled тут."""
    if n == 0:
        return "ноль"
    if n < 0 or n > 999_999:
        raise ValueError("демо-нормализатор понимает 0..999 999")
    thousands, rest = divmod(n, 1000)
    parts = []
    if thousands:
        # «тысяча двести», а не «одна тысяча двести» — так говорят
        word = ("тысяча" if thousands == 1
                else f"{_below_thousand(thousands, feminine=True)} "
                     f"{plural(thousands, 'тысяча', 'тысячи', 'тысяч')}")
        parts.append(word)
    if rest:
        parts.append(_below_thousand(rest))
    return " ".join(parts) or "ноль"


def _rubles(digits: str) -> str:
    n = int(digits.replace(" ", ""))
    return f"{int_to_words(n)} {plural(n, 'рубль', 'рубля', 'рублей')}"


def normalize(text: str) -> str:
    """Минимальный проход: валюта, проценты, оставшиеся числа, аббревиатуры.
    Чего здесь нет (и что всплывает в проде): даты, телефоны, номера карт,
    дробные числа, падежи после предлогов."""
    text = re.sub(r"(\d[\d\s]*)\s*₽", lambda m: _rubles(m.group(1)), text)
    text = re.sub(r"(\d[\d\s]*)\s*руб\.?", lambda m: _rubles(m.group(1)), text)
    text = re.sub(r"(\d+)\s*%",
                  lambda m: f"{int_to_words(int(m.group(1)))} процентов", text)
    text = re.sub(r"\b\d[\d\s]*\b",
                  lambda m: int_to_words(int(m.group(0).replace(" ", ""))), text)
    for abbrev, spoken in ABBREVIATIONS.items():
        text = re.sub(rf"\b{abbrev}\b", spoken, text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()
