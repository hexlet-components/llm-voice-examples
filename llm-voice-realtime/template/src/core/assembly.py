"""Сборка контура из окружения: .env → готовые блоки.

Единая точка сборки: и CLI, и замеры, и smoke получают одни и те же
компоненты, собранные из одних переменных окружения.
"""

from __future__ import annotations

from src.blocks.asr import Transcriber
from src.blocks.llm import LlmStreamer
from src.blocks.tts import Synth
from src.blocks.vad import VadSegmenter
from src.core.config import env, load_env


def build_components():
    """VAD + распознавание + LLM (если задан сервер) + синтез."""
    load_env()
    vad = VadSegmenter(silence_ms=int(env("VAD_SILENCE_MS", "700")))
    asr = Transcriber(size=env("WHISPER_SIZE", "base"),
                      compute_type=env("WHISPER_COMPUTE", "int8"),
                      initial_prompt=env("WHISPER_PROMPT", ""))
    llm = None
    if env("LLM_BASE_URL"):
        llm = LlmStreamer(base_url=env("LLM_BASE_URL"),
                          model=env("LLM_MODEL", "local"),
                          api_key=env("LLM_API_KEY", "not-needed"))
    tts = Synth(voice=env("TTS_VOICE", "sveta"))
    return vad, asr, llm, tts
