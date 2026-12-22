import json
import re
from collections.abc import Iterator

Record = dict[str, str | int]
# событие текстовой проекции хода: источник ("user" или "model"), начало речи
# в миллисекундах от начала первого вопроса о подтверждении и текст
Event = tuple[str, int, str]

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


def phrase_ms(text: str) -> int:
    # заглушка проигрывателя: сколько миллисекунд звучит фраза
    return len(text) * 60


def say(text: str, journal: list[Record]) -> None:
    journal.append({"step": "say", "text": speak(text)})


def user_answer(events: Iterator[Event]) -> tuple[int, str] | None:
    # ответ на подтверждение берётся только из расшифровки речи пользователя
    for source, start_ms, text in events:
        if source == "user":
            return start_ms, text
    return None


def cancel(journal: list[Record], state: str, reason: str) -> bool:
    journal.append({"step": "cancel", "state": state, "text": reason})
    return False


def confirm(phrase: str, events: Iterator[Event], journal: list[Record]) -> bool:
    end_ms = 0  # когда кончил звучать последний вопрос
    for attempt in range(MAX_ASKS):
        prefix = "Не поняла ответ. " if attempt > 0 else ""
        asked = speak(prefix + phrase)
        end_ms += phrase_ms(asked)
        journal.append({"step": "ask", "text": asked, "end_ms": end_ms})
        answer = user_answer(events)
        if answer is None:
            return cancel(journal, "expired", "нет ответа в срок")
        start_ms, text = answer
        verdict = classify_answer(text)
        if verdict == "yes" and start_ms < end_ms:
            verdict = "early"  # согласие началось раньше, чем кончился вопрос
        journal.append(
            {"step": "answer", "text": text, "start_ms": start_ms, "verdict": verdict}
        )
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
        (transfer, [("model", 4100, "Угу."), ("user", 4400, "Да.")]),
        (transfer, [("model", 4100, "Да.")]),
        (transfer, [("user", 1800, "Да.")]),
    ]
    for heard, events in turns:
        for record in hybrid_turn(heard, iter(events)):
            print(json.dumps(record, ensure_ascii=False))
        print()


main()
