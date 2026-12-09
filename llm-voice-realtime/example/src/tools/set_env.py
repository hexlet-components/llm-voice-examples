#!/usr/bin/env python3
"""Записывает KEY=VALUE в .env: заменяет строку с этим ключом или дописывает новую.

  python -m src.tools.set_env LLM_BASE_URL=http://127.0.0.1:11434/v1 LLM_MODEL=qwen3:4b-instruct
"""

from __future__ import annotations

import sys
from pathlib import Path

ENV = Path(".env")


def main() -> None:
    pairs = dict(arg.split("=", 1) for arg in sys.argv[1:])
    lines = ENV.read_text(encoding="utf-8").splitlines()
    left = dict(pairs)
    for i, line in enumerate(lines):
        key = line.split("=", 1)[0].strip()
        if key in left and not line.lstrip().startswith("#"):
            lines[i] = f"{key}={left.pop(key)}"
    lines += [f"{key}={value}" for key, value in left.items()]
    ENV.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for key, value in pairs.items():
        print(f".env: {key}={value}")


if __name__ == "__main__":
    main()
