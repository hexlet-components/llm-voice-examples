# Короткие команды примера. Python берётся из .venv, активировать его не нужно.
PY := .venv/bin/python
OLLAMA_MODEL ?= qwen3:4b-instruct
RUNS ?= 5
OUT ?=
TIMEOUT ?=
ZERO ?=
CASCADE ?= ../../llm-voice-cascade/example/budget.json
WARMUP ?= 1

.PHONY: help setup ollama smoke mic annotate measure measure-moshi compare

help:
	@echo "make setup          - окружение .venv, зависимости и .env из .env.example"
	@echo "make ollama         - скачать модель в Ollama и записать её адрес в .env"
	@echo "make smoke          - проверить стенд, MOSHI_FAKE=1 в .env для проверки без весов"
	@echo "make mic            - живой ход каскада с микрофона, выход по Ctrl+C"
	@echo "make annotate       - разметить конец речи в fixtures/manifest.json"
	@echo "make measure        - бюджет фаз каскада в s2s-baseline.json, RUNS=5 OUT=файл"
	@echo "make measure-moshi  - замер native-модели в s2s-moshi.json, RUNS=5 OUT=файл TIMEOUT=12 ZERO=file-end"
	@echo "make compare        - сравнение с замером каскада, CASCADE=$(CASCADE) WARMUP=1"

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

mic: setup
	@$(PY) -m src.apps.assistant --mic

annotate: setup
	@$(PY) -m src.tools.annotate_fixtures

measure: setup
	@$(PY) -m src.apps.measure --runs $(RUNS) $(if $(OUT),--out $(OUT))

measure-moshi: setup
	@$(PY) -m src.apps.measure_moshi --runs $(RUNS) $(if $(OUT),--out $(OUT)) $(if $(TIMEOUT),--timeout $(TIMEOUT)) $(if $(ZERO),--zero $(ZERO))

compare: setup
	@$(PY) -m src.apps.compare --cascade $(CASCADE) --cascade-warmup $(WARMUP)
