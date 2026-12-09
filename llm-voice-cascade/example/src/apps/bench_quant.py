#!/usr/bin/env python3
"""Бенчмарк квантов одной модели через OpenAI-совместимый API.

Замеряет TTFT и токены в секунду (batch=1, длинный ответ): это режим,
в котором голосовой контур живёт весь вечер. Форматы переключаются
перезапуском сервера — как подготовить варианты (mlx, GGUF, llama-bench),
написано в README.

  python bench_quant.py --variant q8:http://127.0.0.1:8080/v1:qwen3-8b \
                        --variant q4:http://127.0.0.1:8080/v1:qwen3-8b-4bit

Интерпретация: декод упирается в пропускную способность памяти, а не в
вычисления — на каждый токен веса читаются из памяти целиком, поэтому
токены/с почти линейно растут с уменьшением байт на вес. TTFT от кванта
весов выигрывает меньше: префилл упирается в вычисления.
"""

from __future__ import annotations

import argparse
import statistics
import time

try:  # openai 1.x/2.x живёт на httpx, 3.x — на httpx2
    import httpx
except ModuleNotFoundError:
    import httpx2 as httpx  # type: ignore[no-redef]
import openai

PROMPT = ("Составь список из десяти коротких фактов о морских волнах: "
          "по одному предложению на факт, без вступления.")


def bench_variant(label: str, base_url: str, model: str, n_tokens: int,
                  runs: int) -> dict:
    # trust_env=False: системный прокси нередко перехватывает и localhost
    client = openai.OpenAI(base_url=base_url, api_key="not-needed",
                           http_client=httpx.Client(trust_env=False, timeout=300))

    def one_run() -> tuple[float, float, int]:
        start = time.perf_counter()
        ttft: float | None = None
        n = 0
        stream = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": PROMPT}],
            stream=True,
            max_tokens=n_tokens,
            temperature=0.7,
        )
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                if ttft is None:
                    ttft = (time.perf_counter() - start) * 1000
                n += 1
        total = time.perf_counter() - start
        return ttft or 0.0, total, n

    one_run()  # прогрев: первый ход греет KV-кэш и пути сервера
    samples = [one_run() for _ in range(runs)]
    ttfts = [s[0] for s in samples]
    tps = [(s[2] - 1) / (s[1] - s[0] / 1000) for s in samples]  # декод без первого токена: он TTFT
    return {
        "label": label,
        "model": model,
        "ttft_mean_ms": round(statistics.mean(ttfts), 1),
        "tokens_per_sec": round(statistics.mean(tps), 1),
        "runs": runs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="бенчмарк квантов через API")
    parser.add_argument("--variant", action="append", required=True,
                        help="метка:base_url:model, например q4:http://127.0.0.1:8080/v1:qwen3-8b")
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()

    results = []
    for variant in args.variant:
        # Имя модели в Ollama само содержит двоеточие (qwen3:4b-instruct),
        # поэтому адрес отделяется по /v1:, а не по последнему двоеточию.
        label, rest = variant.split(":", 1)
        base_url, sep, model = rest.partition("/v1:")
        if not sep:
            parser.error(f"--variant {variant}: адрес сервера должен кончаться на /v1")
        base_url += "/v1"
        print(f"{label}: {model} @ {base_url} ...", flush=True)
        results.append(bench_variant(label, base_url, model, args.tokens, args.runs))

    print(f"\n{'вариант':<12}{'TTFT, мс':>12}{'токенов/с':>14}   (batch=1, {args.tokens} токенов, {args.runs} прогонов)")
    print("-" * 46)
    for r in results:
        print(f"{r['label']:<12}{r['ttft_mean_ms']:>12.0f}{r['tokens_per_sec']:>14.1f}")
    print("\nнапоминание: сравнивать можно только одну модель в разных "
          "форматах; память варианта смотрите в выводе сервера.")


if __name__ == "__main__":
    main()
