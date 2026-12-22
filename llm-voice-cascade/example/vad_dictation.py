import numpy as np

from src.blocks.asr import Transcriber
from src.blocks.tts import Synth
from src.blocks.vad.silero import VadSegmenter
from src.core.audio import SAMPLE_RATE, VAD_CHUNK
from src.tools.make_fixtures import resample_16k

# сумму диктуют кусками, после «тысячу» и после «рублей» человек задумывается
PARTS = [("Переведите тысячу", 0.2), ("двести рублей", 0.35), ("Маше на карту.", 1.5)]


def silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32)


def dictation(tts: Synth) -> np.ndarray:
    pieces = [silence(0.5)]
    for text, pause in PARTS:
        pcm = resample_16k(tts.synth(text), tts.sample_rate)
        pieces += [pcm.astype(np.float32) / 32768.0, silence(pause)]
    return np.concatenate(pieces)


def split(vad: VadSegmenter, audio: np.ndarray) -> list[np.ndarray]:
    found = []
    for i in range(0, len(audio) - VAD_CHUNK + 1, VAD_CHUNK):
        utterance = vad.push(audio[i : i + VAD_CHUNK])
        if utterance is not None:
            found.append(utterance)
    tail = vad.flush()
    return found if tail is None else [*found, tail]


audio = dictation(Synth())
asr = Transcriber()
for silence_ms in (400, 700, 1000):
    print(f"порог {silence_ms} мс")
    for utterance in split(VadSegmenter(silence_ms=silence_ms), audio):
        print(f"  {len(utterance) / SAMPLE_RATE:.2f} с  {asr.transcribe(utterance)}")
