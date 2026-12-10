# AGENTS.md

Репозиторий создан по шаблону `hexlet-components/component-template` и несёт его общий слой проверок из [dev-quality-gates](https://github.com/mokevnin/dev-quality-gates): mise, hk, commitlint, rumdl, typos, lychee, jactionlint и betterleaks. Стековые проверки здесь это ruff и smoke примеров в `mise.toml`. Раскладка повторяет `hexlet-components/llm-examples`.

## Что ломается при правке

Уроки курсов `hexlethq/courses/ru/llm_voice_cascade_course` и `llm_voice_realtime_course` ссылаются на каталоги `llm-voice-<курс>/example`, `template`, `homework` и на отдельные файлы в них. Переименование или перенос такого пути ломает ссылку в уроке, поэтому он меняется вместе с уроками. Числа замеров в уроках сняты на коде `example/`, и правка, которая меняет вывод скрипта, требует сверки с уроком.

## Откуда материалы

`template/`, `homework/` и `practice.md` взяты из практики вебинаров Рустама Борханова 05.11.2026 и 12.11.2026 без правок текста, кроме ссылок на каталоги. `example/` курса о каскаде вырос из примера первого вебинара, к нему добавлены замена блоков на GigaAM и Piper и скрипты к урокам. `example/` курса о realtime это заготовка второго вебинара с заполненными шагами и скриптами к урокам, готового решения автора в раздаче не было.

## Python

Каждый проект ставится командой `uv sync` из своего каталога, как написано в README и в уроках. Версию Python 3.12 задаёт _.python-version_ проекта. Python 3.15 из образа `images/python` кита здесь не подходит, потому что у onnxruntime, от которого зависит kokoro-onnx, нет колёс под 3.15. README примера realtime ставит PyTorch для Windows с AMD колёсами под cp312.

## Проверки

`mise run check` гоняет линт, ссылки, workflows и секреты. `mise run test` проверяет `TODO` в заготовках и прогоняет smoke обоих примеров. Сервера модели в CI нет, поэтому `scripts/smoke.sh` не считает проверку «LLM: сервер отвечает», а пример realtime идёт на FakeMoshi (`MOSHI_FAKE=1`).
