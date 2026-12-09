import json
import re
from collections.abc import Iterator

Record = dict[str, str | int]
# событие текстовой проекции хода: источник ("user" или "model") и текст
Event = tuple[str, str]

YES_WORDS: set[str] = {"да", "подтверждаю", "верно", "согласен", "согласна"}
NO_WORDS: set[str] = {"нет", "не", "отмена", "отмени", "стоп"}
MAX_ASKS = 2


def classify_answer(text: str) -> str:
    words = re.findall(r"[а-яё]+", text.lower())
    if any(word in NO_WORDS for word in words):
        return "no"
    if words and all(word in YES_WORDS for word in words):
        return "yes"
    return "unclear"


def normalize(text: str) -> str:
    # заглушка нормализатора каскада, которая знает одну сумму
    return text.replace("1200 ₽", "тысячу двести рублей")


def transfer_phrase(amount: int, recipient: str) -> str:
    template = f"Перевести {amount} ₽ {recipient} на карту? Скажите да или нет."
    return normalize(template)


def get_balance() -> str:
    # заглушка банковского API
    return "На карте 25 840 рублей."


def plan_call(text: str) -> Record | None:
    # заглушка текстовой модели агентного контура, которая выбирает вызов
    if "баланс" in text.lower():
        return {"tool": "get_balance"}
    found = re.search(r"(\d+) рублей (\w+)", text)
    if found:
        return {"tool": "transfer", "amount": int(found[1]), "recipient": found[2]}
    return None


def speak(text: str) -> str:
    # заглушка native-модели: озвучивает текст контура и возвращает
    # расшифровку своей речи, которая здесь совпадает с текстом
    return text


def say(text: str, journal: list[Record]) -> None:
    journal.append({"step": "say", "text": speak(text)})


def user_answer(events: Iterator[Event]) -> str | None:
    # ответ на подтверждение берётся только из расшифровки речи пользователя
    for source, text in events:
        if source == "user":
            return text
    return None


def cancel(journal: list[Record], state: str, reason: str) -> bool:
    journal.append({"step": "cancel", "state": state, "text": reason})
    return False


def confirm(phrase: str, events: Iterator[Event], journal: list[Record]) -> bool:
    for attempt in range(MAX_ASKS):
        prefix = "Не поняла ответ. " if attempt > 0 else ""
        journal.append({"step": "ask", "text": speak(prefix + phrase)})
        answer = user_answer(events)
        if answer is None:
            return cancel(journal, "expired", "нет ответа в срок")
        verdict = classify_answer(answer)
        journal.append({"step": "answer", "text": answer, "verdict": verdict})
        if verdict == "yes":
            return True
        if verdict == "no":
            return cancel(journal, "rejected", "отказ пользователя")
    return cancel(journal, "rejected", "нет явного ответа")


def hybrid_turn(heard: str, events: Iterator[Event]) -> list[Record]:
    journal: list[Record] = [{"step": "asr", "text": heard}]
    call = plan_call(heard)
    if call is None:
        say("Не поняла вопрос, повторите, пожалуйста.", journal)
        return journal
    journal.append({"step": "tool_call", **call})
    if call["tool"] == "get_balance":
        # фраза на время вызова звучит, пока инструмент работает
        say("Секунду, смотрю баланс.", journal)
        say(get_balance(), journal)
        return journal
    phrase = transfer_phrase(int(call["amount"]), str(call["recipient"]))
    if confirm(phrase, events, journal):
        journal.append({"step": "execute", "tool": "transfer"})
        say("Перевод отправлен.", journal)
    return journal


def main() -> None:
    transfer = "Переведите 1200 рублей Маше на карту."
    turns: list[tuple[str, list[Event]]] = [
        ("Какой у меня баланс на карте?", []),
        (transfer, [("model", "Угу."), ("user", "Да.")]),
        (transfer, [("model", "Да.")]),
    ]
    for heard, events in turns:
        for record in hybrid_turn(heard, iter(events)):
            print(json.dumps(record, ensure_ascii=False))
        print()


main()
