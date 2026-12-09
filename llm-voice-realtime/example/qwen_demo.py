#!/usr/bin/env python3
"""Демо speech-to-speech: вопрос голосом → ответ голосом по данным из системного промпта.

Qwen2.5-Omni — модель thinker-talker:
  thinker — понимает аудио (Whisper-энкодер внутри) и пишет текст ответа;
  talker  — превращает текст в кодек-токены речи;
  token2wav (DiT + BigVGAN) — синтезирует из них волну 24 кГц.
Всё это скрыто за одним вызовом model.generate(...) — на выходе текст и волна.

Два режима:
  python qwen_demo.py          — вопросы из fixtures/*.wav (детерминированно, для показа);
  python qwen_demo.py --mic    — живой вход с микрофона, ход завершается по паузе.

Каждый ответ печатается текстом, играется в колонки и сохраняется в answers/.
"""

from __future__ import annotations

import argparse
import json
import queue
import time
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

# --- конфигурация демо (правьте под свой показ) ---

MODEL_ID = "Qwen/Qwen2.5-Omni-7B"      # bf16, ~22 ГБ; качается при первом запуске
SPEAKER = "Chelsie"                    # голос ответа: Chelsie (жен.) или Ethan (муж.)
MAX_NEW_TOKENS = 64                    # лимит текста ответа: коротко = быстрее звук
ANSWER_DIR = Path("answers")
FIXTURE_DIR = Path("fixtures")

# системный промпт состоит из двух частей:
# 1) преамбула ОБЯЗАТЕЛЬНА дословно — без неё talker отказывается говорить
#    (требование чекпоинта, transformers предупреждает об этом отдельно);
# 2) после неё — роль и данные, по которым модель отвечает на вопросы.
#    Именно эта часть делает демо: цифру в ответе модель берёт отсюда,
#    а не «из головы» (уберите данные — и модель честно скажет, что не знает).
SYSTEM_PROMPT = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba "
    "Group, capable of perceiving auditory and visual inputs, as well as "
    "generating text and speech."
    "\nТы — голосовой ассистент банка «Альфа-Демо». Отвечай только "
    "по-русски, максимум одно короткое предложение, никогда не "
    "используй иероглифы и латиницу. Если не можешь выполнить операцию — "
    "скажи, что она недоступна, и предложи обратиться в отделение банка. "
    "Данные клиента: на карте *4571 баланс 25 840 рублей; курс доллара "
    "сегодня 92 рубля 40 копеек; кредитный лимит 100 000 рублей."
)

# --- параметры микрофонного режима (16 кГц, как у модели) ---

MIC_RATE = 16000                       # вход thinker'а — 16 кГц
MIC_CHUNK_MS = 30                      # блок чтения микрофона
MIC_PAUSE_MS = 1200                    # столько тишины = фраза закончилась
MIC_MIN_SPEECH_MS = 300                # короче — считаем шумом и выбрасываем
MIC_MAX_S = 15                         # аварийный предел записи одной фразы
RMS_SPEECH = 300                       # int16: ниже — тишина (подберите под микрофон)


def load_model():
    """Модель грузится один раз: thinker+talker+token2wav на GPU, излишек — в RAM.

    attn_implementation="sdpa" — flash-attention 2 недоступен на AMD/ROCm;
    max_memory отдаёт модели почти всю карту, остаток ускорение положит в RAM.
    """
    import logging

    import torch
    from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

    # процессор предупреждает «системный промпт изменён — аудио может не
    # работать» на каждый ход: мы меняем промпт осознанно (данные банка),
    # проверено — talker говорит; для чистоты консоли гасим эти варнинги
    logging.getLogger().setLevel(logging.ERROR)

    if not torch.cuda.is_available():
        raise SystemExit(
            "torch не видит GPU: на CPU omni-модель непрактична. "
            "На Windows+AMD поставьте torch колёсами AMD — см. README.")

    print(f"Загрузка {MODEL_ID} (веса ~22 ГБ, при первом запуске качаются)...")
    t0 = time.time()
    processor = Qwen2_5OmniProcessor.from_pretrained(MODEL_ID)
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        MODEL_ID,
        dtype="auto",
        device_map="auto",
        attn_implementation="sdpa",
        max_memory={0: "22GiB", "cpu": "48GiB"},
    )
    model.eval()
    print(f"Загружена за {time.time() - t0:.0f} с. Системный промпт:\n  {SYSTEM_PROMPT}\n")
    return processor, model


def ask_voice(processor, model, pcm_16k: np.ndarray) -> tuple[str, np.ndarray]:
    """Один ход: аудио вопроса (float32, 16 кГц) → (текст ответа, волна 24 кГц).

    Шаги generate:
      1) apply_chat_template собирает разговор: системный промпт + mel-фичи
         вопроса; 2) thinker читает фичи и пишет текст; 3) talker читает
         скрытые состояния thinker'а и выдаёт кодек-токены; 4) token2wav
         синтезирует волну. Наружу аудио приходит одним пакетом после
         генерации — стриминга кадрами публичный API не даёт.
    """
    # фиче-экстрактор принимает плоский 1-D массив; микрофон отдаёт блоки
    # (N, 1) — канал отдельной размерностью, и np.pad на таком падает
    pcm_16k = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
    conversation = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [{"type": "audio", "audio": pcm_16k}]},
    ]
    inputs = processor.apply_chat_template(
        conversation,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    text_ids, audio = model.generate(
        **inputs,
        speaker=SPEAKER,
        thinker_max_new_tokens=MAX_NEW_TOKENS,
        talker_max_new_tokens=MAX_NEW_TOKENS * 4,   # аудио-токенов ≈ вчетверо больше
    )

    row = text_ids[0]
    n = inputs["input_ids"].shape[1]
    generated = row[n:] if len(row) > n else row      # отрезаем префикс вопроса
    text = processor.tokenizer.decode(
        generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    waveform = audio.reshape(-1).detach().cpu().float().numpy()   # float [-1, 1] @ 24 кГц
    return text.strip(), waveform


def deliver(text: str, waveform: np.ndarray, answer_path: Path, play: bool) -> None:
    """Ответ наружу: печать, сохранение, воспроизведение."""
    print(f"  ответ: {text}")
    pcm16 = (np.clip(waveform, -1.0, 1.0) * 32767).astype(np.int16)
    sf.write(answer_path.with_suffix(".wav"), pcm16, 24000)
    answer_path.with_suffix(".txt").write_text(text, encoding="utf-8")
    if play:
        sd.play(pcm16, 24000)
        sd.wait()   # играем до конца: следующий вопрос не перебивает ответ


def run_fixtures(processor, model, play: bool) -> None:
    """Режим по умолчанию: прогон всех фикстур из manifest.json.

    Фикстуры — wav 16 кГц mono: те же банковские фразы, что звучат на
    занятии. Читаем их как массив и отдаём модели напрямую (без
    перезаписи файлов — перезаписанные копии модель понимает хуже).
    """
    manifest = json.loads(
        (FIXTURE_DIR / "manifest.json").read_text(encoding="utf-8"))
    ANSWER_DIR.mkdir(exist_ok=True)
    for i, phrase in enumerate(manifest["phrases"], start=1):
        pcm, sr = sf.read(FIXTURE_DIR / f"{phrase['id']}.wav", dtype="float32")
        assert sr == 16000, f"{phrase['id']}: нужен wav 16 кГц, в файле {sr}"
        print(f"{i}. «{phrase['text']}»")
        t0 = time.time()
        text, waveform = ask_voice(processor, model, pcm)
        print(f"  ({time.time() - t0:.1f} с на ход)")
        deliver(text, waveform, ANSWER_DIR / f"{i:02d}_{phrase['id']}", play)


def record_until_pause() -> np.ndarray:
    """Живой микрофон: пишет до паузы длиной MIC_PAUSE_MS и возвращает float32 16 кГц.

    Границу фразы ищем простым порогом энергии (RMS): речь началась, когда
    громкость превысила RMS_SPEECH, закончилась — когда столько-то
    миллисекунд подряд тише. Это та же работа, которую в конвейере делает
    VAD-блок, только грубее: демо — не про VAD, а про native-модель.
    """
    chunk = MIC_RATE * MIC_CHUNK_MS // 1000
    chunks: list[np.ndarray] = []
    silent_ms = 0.0
    speech_ms = 0.0
    started = False
    q: queue.Queue = queue.Queue()

    def callback(indata, frames, time_info, status):
        q.put(indata.copy())

    print("Говорите... (пауза завершит запись, Ctrl+C — выход)")
    with sd.InputStream(samplerate=MIC_RATE, channels=1, dtype="int16",
                        blocksize=chunk, callback=callback):
        deadline = time.time() + MIC_MAX_S
        while time.time() < deadline:
            block = q.get()
            rms = float(np.sqrt(np.mean(block.astype(np.float64) ** 2)))
            chunks.append(block)
            if rms >= RMS_SPEECH:
                started = True
                speech_ms += MIC_CHUNK_MS
                silent_ms = 0.0
            elif started:
                silent_ms += MIC_CHUNK_MS
                if silent_ms >= MIC_PAUSE_MS and speech_ms >= MIC_MIN_SPEECH_MS:
                    break
    pcm = np.concatenate(chunks).astype(np.float32) / 32768.0
    if speech_ms < MIC_MIN_SPEECH_MS:
        raise SystemExit("Речи не услышали — проверьте микрофон и RMS_SPEECH.")
    return pcm


def run_mic(processor, model) -> None:
    """Живой режим: слушаем микрофон → ответ → снова слушаем, до Ctrl+C."""
    ANSWER_DIR.mkdir(exist_ok=True)
    i = 0
    try:
        while True:
            pcm = record_until_pause()
            i += 1
            print(f"{i}. (вопрос с микрофона)")
            t0 = time.time()
            text, waveform = ask_voice(processor, model, pcm)
            print(f"  ({time.time() - t0:.1f} с на ход)")
            deliver(text, waveform, ANSWER_DIR / f"{i:02d}_mic", play=True)
    except KeyboardInterrupt:
        print("\nГотово.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="голосовой ассистент на Qwen2.5-Omni: вопрос голосом → ответ голосом")
    parser.add_argument("--mic", action="store_true",
                        help="живой вход с микрофона вместо фикстур")
    parser.add_argument("--no-play", action="store_true",
                        help="не играть ответы в колонки (только файлы)")
    args = parser.parse_args()

    processor, model = load_model()
    if args.mic:
        run_mic(processor, model)
    else:
        run_fixtures(processor, model, play=not args.no_play)


if __name__ == "__main__":
    main()
