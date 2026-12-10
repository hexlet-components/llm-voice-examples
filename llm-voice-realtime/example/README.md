# Пример — голосовой ассистент на Qwen2.5-Omni

Демо speech-to-speech модели: вопрос голосом → ответ голосом. Модель
отвечает по данным из системного промпта (баланс карты, курс доллара).
Русскую речь на входе она понимает, текст ответа пишет на языке вопроса,
а языки озвучки в карточке модели не названы: на демо 12.11.2026 голос
ответа звучал по-китайски при русском тексте.

Архитектура Qwen2.5-Omni — thinker-talker: thinker понимает аудио и
пишет текст ответа, talker озвучивает этот текст (выход 24 кГц). Ход
целиком определяется внешним детектором (конец фразы — конец файла или
пауза в микрофоне). Русский язык и в распознавании, и в озвучке заявлен
у Qwen3-Omni, но ей нужно намного больше памяти.

## Стенд «каскад против Moshi»

Уроки курса снимают замеры на стенде сравнения, а `qwen_demo.py` из разделов ниже это отдельное демо. Стенд запускается командами `make`, их список печатает `make help`. Без `make`, например в Windows, те же шаги выполняются так.

```bash
uv sync
source .venv/bin/activate          # Windows: .venv\Scripts\activate
cp .env.example .env               # без Apple Silicon поставьте MOSHI_FAKE=1

python -m src.smoke                               # make smoke
python -m src.tools.annotate_fixtures             # make annotate
python -m src.apps.measure --runs 5               # make measure
python -m src.apps.measure_moshi --runs 5         # make measure-moshi
python -m src.apps.compare --cascade ../../llm-voice-cascade/example/budget.json --cascade-warmup 1   # make compare
python -m src.apps.assistant --mic                # make mic
```

Живая Moshi работает через `moshi-mlx` и ставится только на macOS с Apple Silicon. На другом железе стенд проверяется на `FakeMoshi` с `MOSHI_FAKE=1` в _.env_.

## Запуск

### 1. Окружение

Окружение с Python 3.12 ставит `uv sync`. PyTorch на Windows + AMD Radeon ставится поверх него колёсами
AMD — версия из PyPI без ROCm GPU не увидит:
<https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/windows/install-pytorch.html>

```bash
uv sync
source .venv/bin/activate   # Windows: .venv\Scripts\activate
uv pip install --no-cache https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_core-7.2.1-py3-none-win_amd64.whl https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm-7.2.1.tar.gz
uv pip install --no-cache "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/torch-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl" "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/torchaudio-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl" "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/torchvision-0.24.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl"
```

После этого скрипты запускаются из активированного окружения командой `python`.
`uv sync` и `uv run` вернут в окружение torch из _uv.lock_ без ROCm.

Проверка GPU: `python -c "import torch; print(torch.cuda.is_available(),
torch.cuda.get_device_name(0))"` → `True Radeon RX 7900 XTX`.

На машине с NVIDIA достаточно `uv sync` —
CUDA-сборка torch придёт из PyPI сама.

### 2. Веса

`Qwen/Qwen2.5-Omni-7B`, bf16, ~22 ГБ — качаются при первом запуске в
кэш Hugging Face (~20 минут на 100 Мбит/с, дальше мгновенно). Влезают в
24 ГБ VRAM почти целиком, излишек ускорение раскладывает в RAM.

### 3. Демо

```bash
python qwen_demo.py           # ответы на фразы из fixtures/
python qwen_demo.py --mic     # живой вход с микрофона (Ctrl+C — выход)
```

Каждый ответ: текст в консоль, звук в колонки, файл в `answers/`
(`NN_*.wav` + `.txt`).

## Как это работает

Один ход модели в `qwen_demo.py`:

1. **Вопрос** — WAV 16 кГц (фикстура или запись с микрофона до паузы).
2. **Системный промпт** — преамбула, без которой talker не говорит
   (требование чекпоинта) + роль ассистента и данные банка.
3. **`processor.apply_chat_template`** — аудио превращается в mel-фичи
   (Whisper-энкодер, 128 бинов) и подставляется в разговор.
4. **`generate`** — thinker читает аудио и пишет текст ответа; talker
   параллельно превращает его в кодек-токены; token2wav (DiT + BigVGAN)
   синтезирует волну.
5. Ответ печатается, играется и сохраняется.

Нюанс стека, важный для честных ожиданий: публичный API transformers
отдаёт аудио одним пакетом после конца генерации — talker в архитектуре
начинает отдавать кадры кодека рано, но наружу их здесь не отдаёт ни
один вызов. Поэтому первый звук ≈ конец генерации (десятки секунд на
ноутбучном GPU), а не 200–500 мс из архитектуры.

## Подводные камни

> **OpenMP.** rocm-sdk и другие библиотеки тащат разные рантаймы OpenMP
> — Windows падает с «Initializing libiomp5md.dll...». Обход:
> `KMP_DUPLICATE_LIB_OK=TRUE`.

> **Кодировка консоли.** Windows-консоль по умолчанию cp1251 — русский
> вывод падает с UnicodeEncodeError. Запускайте с `PYTHONUTF8=1`.

> **Не-ASCII пути.** Часть загрузчиков не открывает пути с кириллицей —
> держите репозиторий и кэш HF на путях без кириллицы, где возможно.

> **Память.** Модель занимает почти всю карту — закройте GPU-ускоренные
> приложения; при OOM уменьшите `MAX_NEW_TOKENS` в шапке скрипта.

> **Прокси.** Веса качаются с HF Hub — если прокси мешает, пустите
> загрузку с пустыми `HTTPS_PROXY`/`HTTP_PROXY`.
