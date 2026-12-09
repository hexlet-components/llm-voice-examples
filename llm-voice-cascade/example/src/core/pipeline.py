"""Ход конвейера: распознанная фраза → ответ голосом, с хронометражем.

Соединяет блоки (vad → asr → llm → tts) в один ход и раскладывает его
латентность на фазы. Два режима:

- overlap=True — конвейер: предложение №1 уходит в синтез, пока модель
  пишет №2;
- overlap=False — наивный контур: сначала полный ответ LLM, потом весь
  синтез.

Разница в first_audio между режимами — цена ожидания.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Iterator

import numpy as np

from src.blocks.asr import Transcriber
from src.blocks.asr.gigaam import GigaAMTranscriber
from src.blocks.llm import LlmStreamer, iter_sentences
from src.blocks.tts import Synth
from src.blocks.tts.normalize import normalize
from src.blocks.tts.piper import PiperSynth
from src.blocks.vad import VadSegmenter, segment_file
from src.core.audio import TTS_SAMPLE_RATE
from src.core.phases import PhaseRun


# ход читается сверху вниз как одна история фаз, поэтому он не дробится
# на функции ради метрики сложности
def turn_from_utterance(  # noqa: C901
    asr: Transcriber | GigaAMTranscriber,
    llm: LlmStreamer | None,
    tts: Synth | PiperSynth,
    phrase_id: str,
    utterance: np.ndarray,
    overlap: bool = True,
    vad_tail_ms: float = 0.0,
    question: str | None = None,
) -> PhaseRun:
    """Ход «фраза собрана → ответ голосом»: распознавание → LLM → синтез.

    Ноль шкалы — момент решения «фраза закончена»; vad_tail_ms — пауза
    тишины, которую конвейер досидел до этого момента.

    question — задать текст запроса модели в обход распознанного текста
    (для сравнительных замеров с фиксированным промптом).
    """
    run = PhaseRun(phrase_id=phrase_id, vad_tail_ms=vad_tail_ms)
    t0 = time.perf_counter()

    def now() -> float:
        # все события — мс от нуля шкалы: вход в ход, сразу после решения
        # VAD «фраза закончена» (сама пауза до решения учтена в vad_tail_ms)
        return (time.perf_counter() - t0) * 1000

    # --- ASR ---
    run.text_in = asr.transcribe(utterance)
    run.mark("asr_done", now())

    # --- LLM → предложения → синтез ---
    # audio_ready: [ (номер предложения, старт, момент готовности, чистая работа) ]
    audio_ready: list[tuple[int, float, float, float]] = []
    sentences: list[str] = []

    # Синтез одного предложения как отложенная задача: выполняется в потоке
    # пула, в audio_ready пишет (номер, старт, готовность, чистая работа) в мс
    # от нуля шкалы. Пополняется из разных потоков — порядок записей не
    # гарантирован, ниже сортируем по моменту готовности.
    # Нормализатор стоит прямо перед синтезом: в sentences и text_out
    # остаётся ответ модели как есть, в звук идёт текст со словами вместо
    # цифр и знаков («1200 ₽» → «тысяча двести рублей»).
    def synth_task(idx: int, text: str) -> tuple[int, np.ndarray]:
        t = time.perf_counter()
        pcm = tts.synth(normalize(text))
        done = (time.perf_counter() - t0) * 1000
        audio_ready.append((idx, (t - t0) * 1000, done, done - (t - t0) * 1000))
        return idx, pcm

    # Очередь синтеза на один поток: очередное предложение уходит в синтез,
    # пока модель пишет следующее, — но синтезаторы идут строго по очереди.
    # Kokoro (~1 с на предложение на CPU) сопоставим с генерацией LLM, и
    # параллельные ONNX-сессии делят ядра: каждая дольше в разы (замер:
    # 0.7 с соло против 3.7 с при четырёх сессиях). Один слот даёт самый
    # быстрый первый звук — он синтезируется без соседей. futures
    # собираются в порядке предложений 1..N — этим ниже пользуется сборка
    # «номер → аудио».
    executor = ThreadPoolExecutor(max_workers=1)
    futures = []

    sentences_llm: list[str] | None = None
    if llm is not None:
        try:
            sentences_llm = []
            deltas = llm.stream_deltas(question or run.text_in)
            seen_first_token = False

            def deltas_with_ttft() -> Iterator[str]:
                # первый СЫРОЙ токен, а не первое завершённое предложение:
                # iter_sentences буферизует дельты до знака конца
                nonlocal seen_first_token
                for delta in deltas:
                    if not seen_first_token:
                        run.mark("llm_first_token", now())
                        seen_first_token = True
                    yield delta

            for sentence in iter_sentences(deltas_with_ttft(), min_chars=8):
                sentences_llm.append(sentence)
                if len(sentences_llm) == 1:
                    # первое предложение собрано — с этого момента его можно
                    # синтезировать, не дожидаясь остальных
                    run.mark("sentence_1", now())
                if overlap:
                    # конвейер: синтез №N уходит в работу, пока модель пишет №N+1
                    futures.append(
                        executor.submit(synth_task, len(sentences_llm), sentence)
                    )
            run.mark("llm_done", now())
            if not overlap:
                # наивный контур: сначала полный ответ, потом весь синтез
                futures = [
                    executor.submit(synth_task, i, s)
                    for i, s in enumerate(sentences_llm, 1)
                ]
            if not sentences_llm:
                # модель не дала ни предложения (квота токенов ушла на
                # reasoning или сервер промолчал) — ход не остаётся без ответа
                sentences_llm = ["Ответ не получен, повторите вопрос."]
                futures = [executor.submit(synth_task, 1, sentences_llm[0])]
        except Exception as e:  # noqa: BLE001 — сервер недоступен: ход живёт эхом
            sentences_llm = [f"Сервер модели не отвечает: {str(e)[:80]}"]
            futures = []
            run.events.pop("llm_first_token", None)
            run.events.pop("sentence_1", None)

    if sentences_llm is None:
        # сервер модели не настроен: эхо-ответ, конвейер ASR→TTS всё равно меряется
        sentences_llm = [f"Вы сказали: {run.text_in}. Сервер модели не настроен."]
        futures = [executor.submit(synth_task, 1, sentences_llm[0])]

    sentences = sentences_llm
    # отметка llm_done для веток без живой LLM (эхо, сбой сервера); после
    # успешной LLM-ветки имя уже занято — setdefault внутри mark сохранит
    # первую метку
    run.mark("llm_done", now())
    run.text_out = " ".join(sentences)

    # result() дожидается своего синтеза: здесь ход синхронизируется со
    # всеми задачами. futures шли в порядке предложений, поэтому zip
    # восстанавливает соответствие «номер → аудио». shutdown(wait=False):
    # результаты уже забраны, ждать остановки потоков не нужно.
    pcm_by_idx = {
        idx: f.result()[1] for idx, f in zip(range(1, len(sentences) + 1), futures)
    }
    executor.shutdown(wait=False)

    if audio_ready:
        audio_ready.sort(key=lambda r: r[2])  # по моменту готовности аудио
        run.mark("sentence_1_audio", audio_ready[0][2])
        run.mark("synth_1_start", audio_ready[0][1])
        run.mark("last_audio", max(r[2] for r in audio_ready))
        run.synth_work_ms = sum(r[3] for r in audio_ready)
        # склейка ответа: предложения по порядку номеров, между ними пауза 250 мс
        parts = []
        for i in range(1, len(sentences) + 1):
            parts.append(pcm_by_idx[i])
            if i < len(sentences):
                parts.append(tts.silence(250))
        run.answer_pcm = np.concatenate(parts)
        run.answer_ms = len(run.answer_pcm) / TTS_SAMPLE_RATE * 1000
    run.n_sentences = len(sentences)
    return run


def run_turn(
    vad: VadSegmenter,
    asr: Transcriber | GigaAMTranscriber,
    llm: LlmStreamer | None,
    tts: Synth | PiperSynth,
    phrase_id: str,
    audio: np.ndarray,
    overlap: bool = True,
    question: str | None = None,
) -> PhaseRun:
    """Один ход по WAV с фразой: VAD → распознавание → LLM → синтез."""
    utterance, tail_ms = segment_file(vad, audio)
    return turn_from_utterance(
        asr,
        llm,
        tts,
        phrase_id,
        utterance,
        overlap=overlap,
        vad_tail_ms=tail_ms,
        question=question,
    )
