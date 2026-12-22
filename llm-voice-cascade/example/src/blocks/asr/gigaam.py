import os
import tempfile

import numpy as np

from src.core.audio import SAMPLE_RATE, save_wav


class GigaAMTranscriber:
    def __init__(self, model_name: str = "v4_rnnt") -> None:
        import gigaam

        self.size = model_name  # measure.py пишет размер и квант в budget.json
        self.compute_type = "float32"
        self.model = gigaam.load_model(model_name, device="cpu")

    def transcribe(self, audio: np.ndarray) -> str:
        # GigaAM читает запись с диска, поэтому фраза ложится во временный WAV
        pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            path = tmp.name
        try:
            save_wav(path, pcm, SAMPLE_RATE)
            result = self.model.transcribe(path)
        finally:
            os.unlink(path)
        # у v4 два выхода, e2e расставляет пунктуацию и пишет числа цифрами
        return result["e2e"].text
