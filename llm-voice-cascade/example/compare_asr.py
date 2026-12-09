import json
import re
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

from src.blocks.asr import Transcriber
from src.core.audio import read_wav


def words(text: str) -> list[str]:
    # регистр, ё и знаки препинания на WER не влияют
    return re.findall(r"\w+", text.lower().replace("ё", "е"))


def word_errors(reference: list[str], hypothesis: list[str]) -> int:
    # row[j] хранит число правок от прочитанной части эталона до hypothesis[:j]
    row = list(range(len(hypothesis) + 1))
    for i, ref_word in enumerate(reference, 1):
        prev, row[0] = row[0], i
        for j, hyp_word in enumerate(hypothesis, 1):
            prev, row[j] = (
                row[j],
                min(
                    row[j] + 1,  # пропуск слова эталона
                    row[j - 1] + 1,  # вставка лишнего слова
                    prev + (ref_word != hyp_word),  # замена или совпадение
                ),
            )
    return row[-1]


def compare(transcribe: Callable[[np.ndarray], str], fixtures: Path) -> None:
    manifest = json.loads((fixtures / "manifest.json").read_text(encoding="utf-8"))
    errors = total = 0
    for phrase in manifest["phrases"]:
        text = transcribe(read_wav(fixtures / f"{phrase['id']}.wav"))
        ref = words(phrase["text"])
        n = word_errors(ref, words(text))
        errors += n
        total += len(ref)
        print(f"{phrase['id']}  {n}/{len(ref)}  {text}")
    print(f"WER {errors}/{total} = {errors / total:.0%}")


if __name__ == "__main__":
    prompt = sys.argv[1] if len(sys.argv) > 1 else ""
    asr = Transcriber(size="base", compute_type="int8", initial_prompt=prompt)
    compare(asr.transcribe, Path("fixtures"))
