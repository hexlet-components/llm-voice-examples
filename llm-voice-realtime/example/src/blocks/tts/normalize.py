"""Нормализация текста для синтеза: правила домена поверх num2words.

Синтезатор разворачивает цифры сам, но знак «₽» молча выпадает,
«%» всегда звучит как «процент», а падежа в строке нет. Нормализатор стоит между моделью и синтезом
и переписывает суммы, проценты, даты и номера карт словами.
Правила идут от частного к общему: общее правило для чисел, сработав
первым, съело бы цифры суммы, даты и карты.
"""

import re

from num2words import num2words

UNITS: dict[str, tuple[str, str, str]] = {
    "₽": ("рубль", "рубля", "рублей"),
    "%": ("процент", "процента", "процентов"),
}

MONTHS: list[str] = [
    "января",
    "февраля",
    "марта",
    "апреля",
    "мая",
    "июня",
    "июля",
    "августа",
    "сентября",
    "октября",
    "ноября",
    "декабря",
]

# Глаголы, после которых сумма стоит в винительном падеже
ACCUSATIVE_AFTER: set[str] = {"перевожу", "переведу", "перевести", "оплатить"}


def plural(n: int, one: str, few: str, many: str) -> str:
    if n % 100 in (11, 12, 13, 14):
        return many
    if n % 10 == 1:
        return one
    if n % 10 in (2, 3, 4):
        return few
    return many


def number_words(n: int, case: str = "nominative") -> str:
    words = num2words(n, lang="ru")
    if case == "accusative":
        # Рубль и процент неодушевлённые, у них винительный совпадает
        # с именительным. Меняется только «одна тысяча» → «одну тысячу».
        # case="accusative" у num2words склоняет как одушевлённое:
        # «двух тысячи», «одного рубль».
        words = re.sub(r"\bодна тысяча\b", "одну тысячу", words)
    # «тысячу двести» без «одну» впереди, так суммы произносят вслух
    return re.sub(r"^одн[ау] (тысяч)", r"\1", words)


def case_before(match: re.Match[str]) -> str:
    words = match.string[: match.start()].split()
    previous = words[-1].lower() if words else ""
    return "accusative" if previous in ACCUSATIVE_AFTER else "nominative"


def read_card(match: re.Match[str]) -> str:
    last = match.group(0).replace(" ", "")[-4:]
    digits = " ".join(num2words(int(d), lang="ru") for d in last)
    return f"с окончанием {digits}"


def read_date(match: re.Match[str]) -> str:
    day, month = int(match.group(1)), int(match.group(2))
    ordinal = num2words(day, lang="ru", to="ordinal", case="genitive", gender="n")
    return f"{ordinal} {MONTHS[month - 1]}"


def read_amount(match: re.Match[str]) -> str:
    n = int(match.group(1).replace(" ", ""))
    unit = plural(n, *UNITS[match.group(2)])
    return f"{number_words(n, case_before(match))} {unit}"


def normalize(text: str) -> str:
    text = re.sub(r"\b\d{4}(?: ?\d{4}){3}\b", read_card, text)
    text = re.sub(r"\b(\d{1,2})\.(0[1-9]|1[0-2])\b", read_date, text)
    text = re.sub(r"(\d{1,3}(?: \d{3})+|\d+) ?([₽%])", read_amount, text)
    text = re.sub(r"\d+", lambda m: number_words(int(m.group(0))), text)
    return text
