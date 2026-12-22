import re

SMALL_MODEL = "qwen3:1.7b-q8_0"
LARGE_MODEL = "qwen3:4b-instruct"

# Шаблонные реплики домена, приведённые к одному виду
TEMPLATE_PHRASES: set[str] = {
    "привет",
    "здравствуйте",
    "спасибо",
    "до скольки вы работаете",
    "до скольки работаете",
}


def canonical(text: str) -> str:
    # Распознаватель возвращает разный регистр и знаки препинания
    text = text.lower().replace("ё", "е")
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def choose_model(text: str) -> str:
    # Малой модели достаётся только реплика целиком из списка
    if canonical(text) in TEMPLATE_PHRASES:
        return SMALL_MODEL
    return LARGE_MODEL


def choose_model_by_word(text: str) -> str:
    # Поиск шаблонного слова внутри реплики, для сравнения
    words = canonical(text).split()
    if any(word in TEMPLATE_PHRASES for word in words):
        return SMALL_MODEL
    return LARGE_MODEL


if __name__ == "__main__":
    phrases = [
        "Привет!",
        "До скольки вы работаете?",
        "Привет! Сколько занимает доставка в казань?",
        "Переведите 1200 рублей машина карту.",
        "Покажи список документов по проекту Orion.",
    ]
    for phrase in phrases:
        print(f"{choose_model(phrase):<17} {choose_model_by_word(phrase):<17} {phrase}")
