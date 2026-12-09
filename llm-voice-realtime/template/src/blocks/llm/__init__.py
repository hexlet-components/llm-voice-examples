"""Домен «языковая модель»: ответ текстом по потоку."""

from .client import LlmStreamer, VOICE_SYSTEM_PROMPT
from .sentences import SENTENCE_END, iter_sentences

__all__ = ["LlmStreamer", "VOICE_SYSTEM_PROMPT", "SENTENCE_END", "iter_sentences"]
