from pathlib import Path

from src.blocks.s2s.resample import FRAME_MS, MOSHI_SAMPLE_RATE, resample, to_frames
from src.core.audio import SAMPLE_RATE, read_wav

for path in sorted(Path("fixtures").glob("phrase_*.wav")):
    audio = read_wav(path)
    frames = to_frames(resample(audio, SAMPLE_RATE, MOSHI_SAMPLE_RATE))
    seconds = len(audio) / SAMPLE_RATE
    print(f"{path.name}: {seconds:.2f} с, кадров по {FRAME_MS:.0f} мс: {len(frames)}")
