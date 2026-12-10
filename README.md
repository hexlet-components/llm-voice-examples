<div align="center">

<a href="https://hexlet.io/?utm_source=github&utm_medium=link&utm_campaign=llm-voice-examples">
    <picture>
        <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Hexlet/brand-assets/master/images/svg/hexlet_wordmark_white_rus.svg">
        <img src="https://raw.githubusercontent.com/Hexlet/brand-assets/master/images/svg/hexlet_wordmark_primary_rus.svg" alt="Хекслет" height="64">
    </picture>
</a>

# Материалы к курсам о голосовых ассистентах на LLM

[![Test](https://github.com/hexlet-components/llm-voice-examples/actions/workflows/test.yml/badge.svg)](https://github.com/hexlet-components/llm-voice-examples/actions/workflows/test.yml)
[![Check](https://github.com/hexlet-components/llm-voice-examples/actions/workflows/check.yml/badge.svg)](https://github.com/hexlet-components/llm-voice-examples/actions/workflows/check.yml)

</div>

Компонент создаёт и поддерживает команда [Хекслета](https://hexlet.io/?utm_source=github&utm_medium=link&utm_campaign=llm-voice-examples), образовательного проекта.

Здесь лежат заготовки, примеры и домашнее задание к двум курсам модуля «Голосовой контур» профессии «LLM-разработчик». Студент клонирует репозиторий по ссылке из урока, снимает замеры на примере своего курса и делает практику в заготовке. Уроки ссылаются на конкретные каталоги и файлы, поэтому переименование или перенос каталога ломает ссылки в уроках. Такая правка идёт вместе с правкой самих уроков.

| Каталог | Курс |
| --- | --- |
| [`llm-voice-cascade`](llm-voice-cascade/) | Голосовой контур из блоков. Распознавание, LLM и синтез |
| [`llm-voice-realtime`](llm-voice-realtime/) | Realtime и speech-to-speech модели |

В `template/` лежит заготовка практики с `TODO`. В `example/` лежит готовый код, на котором уроки снимают замеры, и скрипты к отдельным урокам. В `homework/` лежит домашнее задание с проверкой артефактов. README курса говорит, какой каталог нужен к какой работе.

Каждый проект ставится командой `uv sync` из своего каталога. uv сам ставит Python 3.12 по файлу _.python-version_ и зависимости по _uv.lock_, установить нужно только [uv](https://github.com/Hexlet/ru-instructions/blob/main/uv.md). Для запуска нужен ещё локальный сервер модели с OpenAI-совместимым API, например LM Studio, Ollama или llama.cpp. Веса распознавания и синтеза качаются с Hugging Face при первом запуске.

## Запуск

```sh
mise run setup
mise run test
```

`make <задача>` вызывает ту же задачу mise. `mise run test` проверяет, что в заготовках остались `TODO`, и прогоняет smoke обоих примеров без сервера модели. Каждая проверка запускается и отдельно, например `mise run test:cascade`, полный список печатает `mise tasks`.

## Проверки

`mise run check` гоняет тот же набор, что CI: ruff, разметку, ссылки, workflows и секреты. CI дополнительно запускает каждую задачу `test:*` отдельным заданием.
