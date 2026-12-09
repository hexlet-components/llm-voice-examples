import json
from pathlib import Path

from src.apps.measure import percentile

NATIVE_FIRST_AUDIO_MS = (200.0, 500.0)


def warm_runs(path: Path) -> list[dict[str, float]]:
    runs = json.loads(path.read_text(encoding="utf-8"))["runs"]
    # первый прогон холодный, сервер модели в нём ещё загружал веса
    return [run["phases"] for run in runs[1:]]


def show_inputs() -> None:
    runs = warm_runs(Path("../../llm-voice-cascade/example/budget.json"))
    first_audio = sorted(run["first_audio"] for run in runs)
    floor = sorted(run["vad_tail"] + run["asr"] for run in runs)
    low, high = NATIVE_FIRST_AUDIO_MS
    print(f"прогонов каскада: {len(runs)}")
    for q in (0.50, 0.95):
        cascade = percentile(first_audio, q)
        print(
            f"p{round(q * 100)} first_audio {cascade:.0f} мс, "
            f"разрыв с native {cascade - high:.0f}–{cascade - low:.0f} мс"
        )
    print(f"p50 vad_tail + asr {percentile(floor, 0.50):.0f} мс")


show_inputs()
