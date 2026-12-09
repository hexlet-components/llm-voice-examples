"""Домен «детекция речи»: где кончается фраза."""

from .silero import VadSegmenter, segment_file

__all__ = ["VadSegmenter", "segment_file"]
