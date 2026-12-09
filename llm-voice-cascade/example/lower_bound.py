import json
from pathlib import Path

budget = json.loads(Path("budget.json").read_text(encoding="utf-8"))
runs: list[dict[str, float]] = [run["phases"] for run in budget["runs"]]


def fastest(phase: str) -> float:
    return min(run[phase] for run in runs)


asr = fastest("asr")
llm = fastest("llm_first_sentence")
tts = fastest("tts_first_chunk")
print(f"лучший ход замера: first_audio {fastest('first_audio'):.1f} мс")

for vad_tail in (700.0, 400.0):
    floor = vad_tail + asr
    bound = floor + llm + tts
    print(f"порог {vad_tail:.0f} мс: до модели {floor:.1f} мс, граница {bound:.1f} мс")
