"""Домен «синтез речи», реализация kokoro-ru: русский файнтюн Kokoro-82M
(ONNX, CPU) с G2P через RUAccent.

Голос: три голоса студийных дикторов, записанных по согласию — sveta
(флагман, женский), masha (женский, общий движок с sveta), dima (мужской,
отдельный движок). Скорость на CPU — примерно впятеро быстрее реального
времени (RTF ~0.2 на Apple Silicon), движок ~311 МБ, стайл-пак голоса —
0.5 МБ. Веса — OpenRAIL: коммерческое использование разрешено с
оговорками по применению; код обёртки kokoro-onnx — MIT. Лицензия —
часть продакшен-решения наравне с RTF и качеством.

G2P (текст → фонемы) — отдельный конвейер, самый важный для русского:
RUAccent расставляет ударения и разбирает омографы (за́мок/замо́к),
дальше — espeak-ng с пересобранным словарём, учитывающим ударения, и
позиционная редукция гласных (см. ru_g2p.py, он вендорится из репозитория
kokoro-ru). Числа espeak разворачивает сам, но символы единиц молча
пропадают: «1000 ₽» звучит как «одна тысяча», «12%» — как «двенадцать».
Нормализация текста (normalize.py) закрывает именно это.

При первом запуске качается (~800 МБ суммарно, в кэш ~/.cache):
- движок kokoro-ru (~311 МБ; для dima — свой второй движок) и стайл-пак;
- модели RUAccent (~500 МБ): ударения, омографы, словари. Подводный
  камень: листинг папки turbo3.1 на HF у библиотеки возвращает пустым —
  файлы докачиваются напрямую (см. _ensure_ruaccent).
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from src.core.audio import TTS_SAMPLE_RATE

REPO = "zaakirio/kokoro-ru"
CACHE_DIR = Path.home() / ".cache" / "kokoro-ru"
RUACCENT_DIR = Path.home() / ".cache" / "ruaccent"

VOICES = {
    "sveta": "onnx/model.onnx",
    "masha": "onnx/model.onnx",
    "dima": "onnx/model_dima.onnx",
}

# Папка turbo3.1 у библиотечного листинга HF отдаётся пустой — эти восемь
# файлов докачиваются напрямую (модель омографов RUAccent, ~359 МБ).
_TURBO31_FILES = [
    "added_tokens.json",
    "config.json",
    "merges.txt",
    "model.onnx",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
]


class Synth:
    """kokoro-ru через kokoro-onnx: текст → int16 PCM @ 24 кГц.

    voice — стайл-пак из репозитория kokoro-ru: sveta | masha (общий
    движок) или dima (отдельный). G2P — RuG2P (RUAccent + espeak-ng).
    """

    def __init__(self, voice: str = "sveta", speed: float = 1.0) -> None:
        if voice not in VOICES:
            raise ValueError(
                f"голос {voice!r} неизвестен, доступны: {', '.join(VOICES)}"
            )
        from kokoro_onnx import Kokoro

        engine_path, placeholder = self._ensure_assets(voice)
        self.kokoro = Kokoro(str(engine_path), str(placeholder))
        self.voice = voice
        self.speed = speed
        self.sample_rate = TTS_SAMPLE_RATE
        # RuG2P не потокобезопасен — конвейер примера и так синтезирует
        # предложения строго по очереди (см. src/core/pipeline.py)
        from src.blocks.tts.ru_g2p import RuG2P

        self.g2p = RuG2P(
            espeak_data=CACHE_DIR / "espeak-data",
            vocab_path=CACHE_DIR / "kokoro-config.json",
        )
        self._style = self._load_style(voice)
        # прогрев: первая сессия ONNX на холодных путях дороже — лучше
        # заплатить при старте, чем первым ходом конвейера
        self.synth("Прогрев синтеза.")

    @staticmethod
    def _ensure_assets(voice: str) -> tuple[Path, Path]:
        """Качает движок, стайл-пак и данные G2P в кэш (идемпотентно)."""
        from huggingface_hub import snapshot_download

        snapshot_download(
            REPO,
            local_dir=CACHE_DIR,
            allow_patterns=[
                "kokoro-config.json",
                "espeak-data/*",
                VOICES[voice],
                f"voices/{voice}.bin",
            ],
        )
        _ensure_ruaccent_models()

        placeholder = CACHE_DIR / "voices-placeholder.npy"
        if not placeholder.exists():
            # kokoro-onnx ожидает np-файл таблицы голосов; в kokoro-ru стили
            # передаются массивом, поэтому заглушка
            np.save(placeholder, np.zeros((1, 1, 256), dtype=np.float32))
        return CACHE_DIR / VOICES[voice], placeholder

    @staticmethod
    def _load_style(voice: str) -> np.ndarray:
        """Стайл-пак голоса: float32 [510, 1, 256]."""
        raw = np.fromfile(CACHE_DIR / f"voices/{voice}.bin", dtype=np.float32)
        return raw.reshape(510, 1, 256)

    def synth(self, text: str) -> np.ndarray:
        """Текст предложения → int16 PCM @ 24 кГц."""
        ipa, _oov = self.g2p.phonemize(text)
        samples, sample_rate = self.kokoro.create(
            ipa, voice=self._style, speed=self.speed, is_phonemes=True
        )
        self.sample_rate = sample_rate
        return (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)

    def silence(self, ms: float = 300) -> np.ndarray:
        """Пауза между предложениями ответа, чтобы речь не сливалась."""
        return np.zeros(int(self.sample_rate * ms / 1000), dtype=np.int16)


def _ensure_ruaccent_models() -> None:
    """Модели RUAccent в кэш: библиотека сама качает словари и nn_accent,
    но папку omograph-модели turbo3.1 её листинг HF возвращает пустой —
    докачиваем файлы напрямую до вызова load()."""
    from huggingface_hub import hf_hub_download

    dest = RUACCENT_DIR / "nn" / "nn_omograph" / "turbo3.1"
    if (dest / "model.onnx").exists():
        return
    dest.mkdir(parents=True, exist_ok=True)
    for name in _TURBO31_FILES:
        path = hf_hub_download(
            "ruaccent/accentuator", f"nn/nn_omograph/turbo3.1/{name}"
        )
        shutil.copy(path, dest / name)
