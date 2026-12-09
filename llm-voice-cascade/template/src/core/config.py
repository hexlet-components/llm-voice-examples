"""Окружение: .env без внешних зависимостей.

Конфигурация конвейера живёт в переменных окружения: .env рядом с кодом,
переменные из окружения имеют приоритет — перенастройка без правки файла.
"""

from __future__ import annotations

import os
from pathlib import Path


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
