from collections.abc import Iterator

from src.blocks.llm import iter_sentences

DELTAS = ["Достав", "ка в Каза", "нь занимает ", "два дня. Кур", "ьер позвонит ",
          "за час до ", "приезда."]


def stream() -> Iterator[str]:
    for n, delta in enumerate(DELTAS, 1):
        print(f"дельта {n}: {delta!r}")
        yield delta


for sentence in iter_sentences(stream(), min_chars=8):
    print(f"  предложение: {sentence}")
