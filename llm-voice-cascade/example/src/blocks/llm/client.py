"""Домен «языковая модель», реализация: любой OpenAI-совместимый сервер
(LM Studio, vLLM, LiteLLM), streaming.

streaming здесь — не украшение: голосовой ответ начинается с первого
предложения, ждать полной генерации нельзя.
"""

from __future__ import annotations

from typing import Iterator

VOICE_SYSTEM_PROMPT = (
    "Ты голосовой ассистент. Отвечай коротко: одно-два предложения, "
    "только то, что спросили. Числа и суммы пиши словами — их будет "
    "читать синтезатор речи. Не используй списки, скобки и смайлы."
)


class LlmStreamer:
    """Клиент любого OpenAI-совместимого сервера: LM Studio, vLLM, LiteLLM."""

    def __init__(self, base_url: str, model: str, api_key: str = "not-needed",
                 system_prompt: str = VOICE_SYSTEM_PROMPT, max_tokens: int = 400,
                 reasoning_effort: str | None = None):
        try:  # openai 1.x/2.x живёт на httpx, 3.x — на httpx2
            import httpx
        except ModuleNotFoundError:
            import httpx2 as httpx  # type: ignore[no-redef]
        import openai
        # trust_env=False: системный прокси нередко перехватывает и localhost —
        # тогда клиент «внезапно недоступен» и всё виснет. Это оно.
        self.client = openai.OpenAI(
            base_url=base_url,
            api_key=api_key,
            http_client=httpx.Client(trust_env=False, timeout=120),
        )
        self.model = model
        self.system_prompt = system_prompt
        self.max_tokens = max_tokens
        # Модели с рассуждением (Qwen3-1.7B) нужно значение "none". По умолчанию
        # параметр не уходит на сервер, его знают не все серверы.
        self.options = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}

    def stream_deltas(self, user_text: str) -> Iterator[str]:
        """Generator строк-токенов от сервера модели."""
        stream = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_text},
            ],
            stream=True,
            max_tokens=self.max_tokens,
            temperature=0.3,
            **self.options,
        )
        n_deltas = 0
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                n_deltas += 1
                yield chunk.choices[0].delta.content
        if not n_deltas:
            # Некоторые серверы (LM Studio) отвечают 200 на неправильный
            # путь: SDK исключения не видит, поток просто пуст. Например,
            # LLM_BASE_URL без /v1 — запрос уходит на /chat/completions.
            raise RuntimeError(
                "сервер вернул пустой поток: проверьте LLM_BASE_URL "
                "(обычно кончается на /v1) и имя модели (GET /v1/models)")
