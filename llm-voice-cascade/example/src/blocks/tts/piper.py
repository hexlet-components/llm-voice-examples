from pathlib import Path

import numpy as np
from piper_tts import PiperVoice

from src.core.audio import TTS_SAMPLE_RATE


class PiperSynth:
    """Piper за контрактом синтезатора: текст → int16 PCM @ 24 кГц."""

    def __init__(self, model_path: str) -> None:
        self.piper = PiperVoice.load(model_path)
        self.voice = Path(model_path).stem
        self.sample_rate = TTS_SAMPLE_RATE
        # прогрев, как у kokoro-ru: первый вызов ONNX дороже остальных
        self.synth("Прогрев синтеза.")

    def synth(self, text: str) -> np.ndarray:
        """Текст предложения → int16 PCM @ 24 кГц."""
        chunks = list(self.piper.synthesize(text))
        if not chunks:  # пустая строка или одни знаки препинания
            return np.zeros(0, dtype=np.int16)
        pcm = np.concatenate(
            [np.frombuffer(c.audio_int16_bytes, dtype=np.int16) for c in chunks]
        )
        # Piper отдаёт 22 050 Гц, контур склеивает и играет ответ в 24 кГц
        return resample(pcm, chunks[0].sample_rate, self.sample_rate)

    def silence(self, ms: float = 300) -> np.ndarray:
        return np.zeros(int(self.sample_rate * ms / 1000), dtype=np.int16)


def resample(pcm: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Линейная интерполяция, для речи её достаточно."""
    n_out = int(len(pcm) * dst_rate / src_rate)
    return np.interp(
        np.linspace(0, len(pcm) - 1, n_out),
        np.arange(len(pcm)),
        pcm.astype(np.float64),
    ).astype(np.int16)
