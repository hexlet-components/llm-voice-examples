"""Перебивание: остановить звук, отменить генерацию и сбросить очередь синтеза.

Модель, синтезатор, проигрыватель и детектор речи заменены заглушками,
поэтому микрофон, сервер модели и веса не нужны. Модель отдаёт ответ
по предложениям, синтезатор в отдельном потоке кладёт звук в очередь,
проигрыватель берёт из неё куски по 20 мс. На отметке BARGE_IN_MS
пользователь перебивает ассистента. Звук гаснет с затуханием, всё
несыгранное отменяется, а звук прежнего хода, готовый позже,
отсекается по номеру хода.

  python barge_in_demo.py
"""

import queue
import time
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np

from fade_demo import FADE_MS, stop_with_fade

RATE = 24000
CHUNK = RATE // 50  # 20 мс
BARGE_IN_MS = 1500  # отметка ответа, на которой заговорил пользователь
ANSWER = [
    "Проверила карту.",
    "На ней 25 840 рублей.",
    "Кредитный лимит равен 100 тысячам.",
    "Курс доллара сегодня 80 рублей.",
    "Перевод Маше занимает минуту.",
    "Чем ещё помочь?",
]


def model_stream(sentences: list[str]) -> Iterator[str]:
    for number, sentence in enumerate(sentences, 1):
        # шестое предложение модель пишет долго, и перебивание застаёт её за ним
        time.sleep(2.5 if number == 6 else 0.05)
        yield sentence


def speaker(pcm: np.ndarray) -> None:
    time.sleep(len(pcm) / RATE)  # звук играется столько, сколько длится


class VoiceLoop:
    def __init__(self) -> None:
        self.turn = 1  # номер текущего хода
        self.audio: queue.Queue = queue.Queue()
        self.model_pool = ThreadPoolExecutor(max_workers=1)
        self.tts_pool = ThreadPoolExecutor(max_workers=1)
        self.jobs: list[Future] = []

    def synth(self, turn: int, text: str) -> None:
        time.sleep(0.6)  # синтез предложения занимает 600 мс
        pcm = np.full(RATE, 3000, dtype=np.int16)  # секунда звука
        self.audio.put((turn, text, pcm))

    def generate(self, turn: int, sentences: Iterator[str]) -> None:
        for sentence in sentences:
            if turn != self.turn:
                print(f"генерация хода {turn} остановлена на: {sentence}")
                return
            self.jobs.append(self.tts_pool.submit(self.synth, turn, sentence))
        # метка конца ответа идёт через тот же пул и встаёт после всего звука
        end = (turn, None, None)
        self.jobs.append(self.tts_pool.submit(self.audio.put, end))

    def start_answer(self, sentences: list[str]) -> Future:
        stream = model_stream(sentences)
        return self.model_pool.submit(self.generate, self.turn, stream)

    def barge_in(self) -> None:
        self.turn += 1  # всё, что помечено прежним номером, устарело
        cancelled = sum(job.cancel() for job in self.jobs)
        self.jobs = []
        dropped = 0
        while not self.audio.empty():
            self.audio.get()
            dropped += 1
        print(f"снято из очереди синтеза: {cancelled}")
        print(f"выброшено из очереди звука: {dropped}")


def play(voice: VoiceLoop, barge_in_ms: int | None = None) -> int:
    played = 0  # сыгранные сэмплы ответа
    while True:
        turn, text, pcm = voice.audio.get()
        if turn != voice.turn:
            print(f"отброшен поздний звук хода {turn}: {text}")
            continue
        if text is None:
            return played
        print(f"ход {turn}, играет: {text}")
        for pos in range(0, len(pcm), CHUNK):
            # на месте детектора речи стоит отметка из сценария
            if barge_in_ms is not None and played >= RATE * barge_in_ms // 1000:
                tail = stop_with_fade(pcm[pos:], 0, RATE * FADE_MS // 1000)
                voice.barge_in()
                speaker(tail)
                played += len(tail)
                print(f"затухание {len(tail)} сэмплов, последний {tail[-1]}")
                return played
            chunk = pcm[pos : pos + CHUNK]
            speaker(chunk)
            played += len(chunk)


def main() -> None:
    loop = VoiceLoop()
    model = loop.start_answer(ANSWER)
    played = play(loop, BARGE_IN_MS)
    print(f"сыграно {played * 1000 // RATE} мс ответа")
    model.result()  # чтобы строки вывода шли в одном порядке
    loop.start_answer(["Слушаю вас."])
    play(loop)
    loop.model_pool.shutdown()
    loop.tts_pool.shutdown()


if __name__ == "__main__":
    main()
