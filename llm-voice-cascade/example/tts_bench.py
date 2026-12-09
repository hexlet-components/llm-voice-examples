import statistics
import time

from src.blocks.tts import Synth
from src.blocks.tts.piper import PiperSynth

ANSWER = "Доставка в Казань занимает от двух до четырёх дней."


def measure_synth(
    tts: Synth | PiperSynth, text: str, runs: int = 5
) -> tuple[float, float]:
    """Медиана чистой работы синтеза в мс и RTF на одном тексте."""
    works = []
    for _ in range(runs):
        start = time.perf_counter()
        pcm = tts.synth(text)
        works.append(time.perf_counter() - start)
    work_s = statistics.median(works)
    audio_s = len(pcm) / tts.sample_rate
    return work_s * 1000, work_s / audio_s


if __name__ == "__main__":
    for tts in (Synth(voice="sveta"), PiperSynth("models/ru_RU-denis-medium.onnx")):
        work_ms, rtf = measure_synth(tts, ANSWER)
        print(f"{tts.voice:<20} {work_ms:>6.0f} мс   RTF {rtf:.2f}")
