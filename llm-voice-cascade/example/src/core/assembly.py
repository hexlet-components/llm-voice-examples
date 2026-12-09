"""Сборка контура из окружения: .env → готовые блоки.

Единая точка сборки: и CLI, и замеры, и smoke получают одни и те же
компоненты, собранные из одних переменных окружения. Реализацию блока
выбирает переменная: ASR_ENGINE (whisper | gigaam) и TTS_ENGINE
(kokoro | piper). Значения по умолчанию собирают исходный контур,
поэтому прежние замеры воспроизводятся без правки .env.
"""

from src.blocks.asr import Transcriber
from src.blocks.asr.gigaam import GigaAMTranscriber
from src.blocks.llm import LlmStreamer
from src.blocks.tts import Synth
from src.blocks.tts.piper import PiperSynth
from src.blocks.vad import VadSegmenter
from src.core.config import ASR_ENGINES, TTS_ENGINES, env, env_choice, load_env


def build_components() -> tuple[
    VadSegmenter,
    Transcriber | GigaAMTranscriber,
    LlmStreamer | None,
    Synth | PiperSynth,
]:
    """VAD + распознавание + LLM (если задан сервер) + синтез."""
    load_env()
    vad = VadSegmenter(silence_ms=int(env("VAD_SILENCE_MS", "700")))
    if env_choice("ASR_ENGINE", "whisper", ASR_ENGINES) == "gigaam":
        # подсказки у GigaAM нет, переменные WHISPER_* здесь не участвуют
        asr = GigaAMTranscriber("v4_rnnt")
    else:
        asr = Transcriber(
            size=env("WHISPER_SIZE", "base"),
            compute_type=env("WHISPER_COMPUTE", "int8"),
            initial_prompt=env("WHISPER_PROMPT", ""),
        )
    llm = None
    if env("LLM_BASE_URL"):
        llm = LlmStreamer(
            base_url=env("LLM_BASE_URL"),
            model=env("LLM_MODEL", "local"),
            api_key=env("LLM_API_KEY", "not-needed"),
        )
    if env_choice("TTS_ENGINE", "kokoro", TTS_ENGINES) == "piper":
        tts = PiperSynth(env("PIPER_VOICE", "models/ru_RU-denis-medium.onnx"))
    else:
        tts = Synth(voice=env("TTS_VOICE", "sveta"))
    return vad, asr, llm, tts
