#!/usr/bin/env bash
# smoke примера курса в чистом окружении с версиями из uv.lock. Студент ставит
# пример командой uv sync, а здесь torch берётся сборкой под CPU той же версии,
# потому что CUDA в CI не нужна, а uv sync выбора сборки torch не умеет.
# Сервера модели в CI нет, поэтому проверка «LLM: сервер отвечает» не считается.
set -uo pipefail
cd "$1"
uv lock --check || exit 1
uv venv -q --allow-existing .venv
uv export -q --frozen --no-hashes --no-emit-project -o .venv/locked.txt || exit 1
uv pip install -q --python .venv --torch-backend cpu -r .venv/locked.txt || exit 1
[ -f .env ] || cp .env.example .env
out=$(MOSHI_FAKE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 .venv/bin/python -m src.smoke 2>&1)
printf '%s\n' "$out"
if ! printf '%s\n' "$out" | grep -q '^итог:'; then
  echo "smoke не дошёл до итога" >&2
  exit 1
fi
failed=$(printf '%s\n' "$out" | grep -E '^ *✗' | grep -v '✗ LLM: сервер' || true)
if [ -n "$failed" ]; then
  echo "Упали проверки, которым сервер модели не нужен" >&2
  exit 1
fi
