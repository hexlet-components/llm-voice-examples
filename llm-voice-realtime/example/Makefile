# Короткие команды примера. Python берётся из .venv, активировать его не нужно.
PY := .venv/bin/python
OLLAMA_MODEL ?= qwen3:4b-instruct
RUNS ?= 5

.PHONY: help setup ollama smoke mic measure measure-moshi compare

help:
	@echo "make setup          - окружение .venv, зависимости и .env из .env.example"
	@echo "make ollama         - скачать модель в Ollama и записать её адрес в .env"
	@echo "make smoke          - проверить стенд, MOSHI_FAKE=1 в .env для проверки без весов"
	@echo "make mic            - живой ход каскада с микрофона, выход по Ctrl+C"
	@echo "make measure        - бюджет фаз каскада, RUNS=5"
	@echo "make measure-moshi  - замер native-модели в s2s-moshi.json"
	@echo "make compare        - сравнение с замером каскада из llm-voice-cascade"

setup: .venv .env

.venv:
	python3.12 -m venv .venv
	$(PY) -m pip install -r requirements.txt

.env:
	cp .env.example .env

ollama: setup
	@ollama list >/dev/null 2>&1 || { echo "Сервер Ollama не отвечает. Запустите ollama serve в отдельном терминале и повторите make ollama." >&2; exit 1; }
	ollama pull $(OLLAMA_MODEL)
	$(PY) -m src.tools.set_env LLM_BASE_URL=http://127.0.0.1:11434/v1 LLM_MODEL=$(OLLAMA_MODEL)

smoke: setup
	$(PY) -m src.smoke

mic: setup
	$(PY) -m src.apps.assistant --mic

measure: setup
	$(PY) -m src.apps.measure --runs $(RUNS)

measure-moshi: setup
	$(PY) -m src.apps.measure_moshi

compare: setup
	$(PY) -m src.apps.compare --cascade ../../llm-voice-cascade/example/budget.json --cascade-warmup 1
