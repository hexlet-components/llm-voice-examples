import json
import re
from collections.abc import Iterator

from src.blocks.tts.normalize import normalize

YES_WORDS: set[str] = {"да", "подтверждаю", "верно", "согласен", "согласна"}
NO_WORDS: set[str] = {"нет", "не", "отмена", "отмени", "стоп"}
MAX_ASKS = 2

Record = dict[str, str | int]


def classify_answer(text: str) -> str:
    words = re.findall(r"[а-яё]+", text.lower())
    if any(word in NO_WORDS for word in words):
        return "no"
    if words and all(word in YES_WORDS for word in words):
        return "yes"
    return "unclear"


def transfer_phrase(amount: int, recipient: str) -> str:
    template = f"Перевести {amount} ₽ {recipient} на карту? Скажите да или нет."
    return normalize(template)


def transfer(key: str, amount: int, recipient: str, done: dict[str, str]) -> str:
    # Повторный вызов с тем же ключом получает прежний результат без перевода
    if key not in done:
        done[key] = f"перевод {len(done) + 1}, {amount} ₽ {recipient}"
    return done[key]


def cancel(journal: list[Record], state: str, reason: str) -> bool:
    journal.append({"step": "cancel", "state": state, "text": reason})
    return False


def confirm(phrase: str, answers: Iterator[str | None], journal: list[Record]) -> bool:
    for attempt in range(MAX_ASKS):
        prefix = "Не поняла ответ. " if attempt > 0 else ""
        journal.append({"step": "ask", "text": prefix + phrase})
        # None означает, что за время ожидания детектор речи не услышал ответа.
        # Закончившийся поток ответов тоже даёт None
        answer = next(answers, None)
        if answer is None:
            return cancel(journal, "expired", "нет ответа в срок")
        verdict = classify_answer(answer)
        journal.append({"step": "answer", "text": answer, "verdict": verdict})
        if verdict == "yes":
            return True
        if verdict == "no":
            return cancel(journal, "rejected", "отказ пользователя")
    return cancel(journal, "rejected", "нет явного ответа")


def transfer_turn(
    heard: str,
    amount: int,
    recipient: str,
    answers: list[str | None],
    key: str,
    done: dict[str, str],
) -> list[Record]:
    journal: list[Record] = [
        {"step": "asr", "text": heard},
        {
            "step": "tool_call",
            "tool": "transfer",
            "amount": amount,
            "recipient": recipient,
        },
    ]
    if confirm(transfer_phrase(amount, recipient), iter(answers), journal):
        result = transfer(key, amount, recipient, done)
        journal.append(
            {"step": "execute", "tool": "transfer", "key": key, "result": result}
        )
    return journal


def show_verdicts() -> None:
    for answer in [
        "Да.",
        "Да, подтверждаю.",
        "Угу.",
        "Ага, давай.",
        "Да, только не Маше, а Мише.",
        "Нет, отмена.",
    ]:
        print(f"{answer:<30} {classify_answer(answer)}")


def show_retry() -> None:
    done: dict[str, str] = {}
    # Второй вызов с ключом pending-1 изображает повтор после потерянного ответа
    for key in ["pending-1", "pending-1", "pending-2"]:
        print(f"{key}: {transfer(key, 1200, 'Маше', done)}")
    print(f"переводов: {len(done)}")


def show_turns() -> None:
    done: dict[str, str] = {}
    heard = "Переведите 1200 рублей Маше на карту."
    scenarios: list[list[str | None]] = [
        ["Угу.", "Да, подтверждаю."],
        ["Да, только не Маше, а Мише."],
        ["Угу.", None],
    ]
    for number, answers in enumerate(scenarios, start=1):
        print()
        key = f"pending-{number}"
        for record in transfer_turn(heard, 1200, "Маше", answers, key, done):
            print(json.dumps(record, ensure_ascii=False))


if __name__ == "__main__":
    show_verdicts()
    show_turns()
    print()
    show_retry()
