"""Окружение: .env без внешних зависимостей.

Конфигурация конвейера живёт в переменных окружения: .env рядом с кодом,
переменные из окружения имеют приоритет — перенастройка без правки файла.
"""

import os
from pathlib import Path

# Реализации блоков, между которыми выбирает сборка (src/core/assembly.py)
ASR_ENGINES: tuple[str, ...] = ("whisper", "gigaam")
TTS_ENGINES: tuple[str, ...] = ("kokoro", "piper")


def load_env(path: str = ".env") -> None:
    """Читает KEY=VALUE из .env; переменные из окружения имеют приоритет."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


def env(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


def env_choice(name: str, default: str, allowed: tuple[str, ...]) -> str:
    """Значение из списка допустимых. Опечатка в .env («Piper», «kokoru»)
    иначе молча собрала бы контур на реализации по умолчанию."""
    value = env(name, default)
    if value not in allowed:
        raise ValueError(f"{name}={value!r}, допустимо: {', '.join(allowed)}")
    return value
