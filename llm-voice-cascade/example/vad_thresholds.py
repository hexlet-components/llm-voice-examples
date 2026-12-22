from src.blocks.vad.silero import VadSegmenter, segment_file
from src.core.audio import read_wav

audio = read_wav("fixtures/phrase_1.wav")
for silence_ms in (200, 300, 400, 700, 1000):
    utterance, tail_ms = segment_file(VadSegmenter(silence_ms=silence_ms), audio)
    print(
        f"порог {silence_ms} мс, фраза {len(utterance) / 16000:.2f} с, vad_tail {tail_ms:.0f} мс"
    )
