# Realtime и speech-to-speech модели

Сравнение каскада с native-моделью (Moshi) на одних фразах, перебивание, работа со звуком и гибридный контур.

| Каталог | Что внутри |
| --- | --- |
| [`practice.md`](practice.md) | пошаговая практика вебинара |
| [`template/`](template/) | стенд сравнения с пятью шагами `TODO`, с него начинается практика |
| [`example/`](example/) | стенд с заполненными шагами, на нём уроки снимают замеры, и скрипты к урокам |

Moshi в `example/` запускается через MLX на Apple Silicon. Без весов стенд проверяется на FakeMoshi с `MOSHI_FAKE=1`.

```bash
cd example
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
MOSHI_FAKE=1 python -m src.smoke
```
