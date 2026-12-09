import numpy as np
from scipy.signal import resample_poly

from src.blocks.s2s.resample import resample

t = np.arange(24000) / 24000
tone = (0.5 * np.sin(2 * np.pi * 5000 * t) * 32767).astype(np.int16)


def report(name: str, pcm: np.ndarray, rate: int) -> None:
    spectrum = np.abs(np.fft.rfft(pcm))
    peak_hz = np.fft.rfftfreq(len(pcm), 1 / rate)[spectrum.argmax()]
    rms = np.sqrt(np.mean(pcm.astype(np.float64) ** 2))
    print(f"{name}: пик на {peak_hz:.0f} Гц, RMS {rms:.0f}")


report("24 кГц, исходный тон", tone, 24000)
report("8 кГц, resample", resample(tone, 24000, 8000), 8000)
report("8 кГц, resample_poly", resample_poly(tone, 1, 3), 8000)
