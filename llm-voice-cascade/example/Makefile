# Короткие команды примера. Python берётся из .venv, активировать его не нужно.
PY := .venv/bin/python
OLLAMA_MODEL ?= qwen3:4b-instruct
FILE ?= fixtures/phrase_1.wav
RUNS ?= 5
OUT ?= budget.json
OVERLAP ?= 1

.PHONY: help setup ollama smoke turn mic measure

help:
	@echo "make setup    - окружение .venv, зависимости и .env из .env.example"
	@echo "make ollama   - скачать модель в Ollama и записать её адрес в .env"
	@echo "make smoke    - проверить пример на файлах fixtures/"
	@echo "make turn     - один ход по файлу, FILE=fixtures/phrase_2.wav"
	@echo "make mic      - живой ход с микрофона, выход по Ctrl+C"
	@echo "make measure  - бюджет фаз, RUNS=5 OUT=budget.json, OVERLAP=0 для наивного контура"

setup: $(PY) .env

# Цель это сам интерпретатор: после неудачной установки .venv удаляется,
# и повторный make setup ставит окружение заново.
$(PY):
	@python3.12 -m venv .venv || { rm -rf .venv; echo "Не удалось создать .venv. На Ubuntu и Debian нужен пакет python3.12-venv: sudo apt install python3.12-venv" >&2; exit 1; }
	$(PY) -m pip install -r requirements.txt || { rm -rf .venv; exit 1; }

.env:
	cp .env.example .env

ollama: setup
	@ollama list >/dev/null 2>&1 || { echo "Сервер Ollama не отвечает. Запустите ollama serve в отдельном терминале и повторите make ollama." >&2; exit 1; }
	ollama pull $(OLLAMA_MODEL)
	$(PY) -m src.tools.set_env LLM_BASE_URL=http://127.0.0.1:11434/v1 LLM_MODEL=$(OLLAMA_MODEL)

smoke: setup
	@$(PY) -m src.smoke

turn: setup
	@$(PY) -m src.apps.assistant --file $(FILE)

mic: setup
	@$(PY) -m src.apps.assistant --mic

measure: setup
	@$(PY) -m src.apps.measure --runs $(RUNS) --out $(OUT) $(if $(filter 0,$(OVERLAP)),--no-overlap)
