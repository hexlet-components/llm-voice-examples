import json
from pathlib import Path
from statistics import median

from src.apps.measure import percentile

NATIVE_FIRST_AUDIO_MS = (200.0, 500.0)
COLD_TTFT_RATIO = 5.0


def warm_runs(path: Path) -> list[dict[str, float]]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    # прогоны без первого токена или без звука синтеза в сводку не идут
    runs = [
        run["phases"]
        for run in doc["runs"]
        if run["phases"]["llm_ttft"] and run["phases"]["tts_first_chunk"]
    ]
    # холодный первый прогон выдаёт llm_ttft: сервер модели ещё загружал веса
    rest = [run["llm_ttft"] for run in runs[1:]]
    if rest and runs[0]["llm_ttft"] > COLD_TTFT_RATIO * median(rest):
        return runs[1:]
    return runs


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
