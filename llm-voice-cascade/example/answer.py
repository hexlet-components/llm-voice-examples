from collections.abc import Iterator

from openai import OpenAI

from router import choose_model
from src.blocks.llm.client import VOICE_SYSTEM_PROMPT
from src.core.config import env, load_env

load_env()
# Тот же сервер, что у контура, он держит обе модели
client = OpenAI(base_url=env("LLM_BASE_URL"), api_key="not-needed")


def stream_answer(text: str) -> Iterator[str]:
    model = choose_model(text)  # решение принимается до запроса к серверу
    stream = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": VOICE_SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
        stream=True,
        max_tokens=200,
        reasoning_effort="none",  # малая Qwen3 отвечает без рассуждения
    )
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content
