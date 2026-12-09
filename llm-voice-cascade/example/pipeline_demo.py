import time
from collections.abc import Iterator

import numpy as np

from src.core.pipeline import turn_from_utterance

ANSWER = ("Доставка в Казань занимает два дня. "
          "Курьер позвонит за час до приезда. "
          "Оплатить заказ можно при получении.")


class FakeAsr:
    def transcribe(self, utterance: np.ndarray) -> str:
        return "Сколько занимает доставка в Казань?"


class FakeLlm:
    def stream_deltas(self, user_text: str) -> Iterator[str]:
        time.sleep(0.2)  # первый токен через 200 мс
        for word in ANSWER.split(" "):
            time.sleep(0.08)  # слово каждые 80 мс
            yield word + " "


class FakeTts:
    def synth(self, text: str) -> np.ndarray:
        time.sleep(0.4)  # синтез предложения занимает 400 мс
        return np.zeros(24000, dtype=np.int16)

    def silence(self, ms: float) -> np.ndarray:
        return np.zeros(int(24 * ms), dtype=np.int16)


for overlap in (False, True):
    run = turn_from_utterance(FakeAsr(), FakeLlm(), FakeTts(), "phrase_1",
                              np.zeros(16000, dtype=np.float32), overlap=overlap)
    e = run.events
    print(f"overlap={overlap}: synth_1_start={e['synth_1_start']:.0f} мс, "
          f"llm_done={e['llm_done']:.0f} мс, "
          f"first_audio={run.phases()['first_audio']:.0f} мс")
