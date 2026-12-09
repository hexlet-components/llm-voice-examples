# Голосовой контур из блоков. Распознавание, LLM и синтез

Голосовой ассистент, собранный каскадом из детектора речи, распознавателя, языковой модели и синтезатора, с замером задержки по фазам.

| Каталог | Что внутри |
| --- | --- |
| [`practice.md`](practice.md) | пошаговая практика вебинара |
| [`template/`](template/) | каркас контура с `TODO`, с него начинается практика |
| [`example/`](example/) | готовый контур, на нём уроки снимают замеры, и скрипты к урокам |
| [`example/measurements/`](example/measurements/) | замеры примера на другом компьютере для сверки своих чисел |
| [`homework/`](homework/) | домашнее задание и `check.py`, который проверяет бюджеты фаз до и после |

```bash
cd example
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python -m src.smoke
```
