"""Ручной диалог с агентом через OpenRouter."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

from openai import OpenAIError

from agent.config import build_agent, load_config
from agent.llm import OpenAICompatLLM
from agent.types import Event
from evals.cache import CachedLLM


def _print_trace(events: list[Event], elapsed_ms: int) -> None:
    input_tokens = output_tokens = 0
    for event in events:
        parts = [f"[{event.kind}] {event.name}", event.status, f"{event.ms} мс"]
        if event.usage is not None:
            usage = event.usage
            input_tokens += usage.input_tokens
            output_tokens += usage.output_tokens
            parts.append(f"токены вход/выход {usage.input_tokens}/{usage.output_tokens}")
        if event.data:
            parts.append(json.dumps(event.data, ensure_ascii=False, default=str))
        print(" | ".join(parts))
    print(f"Ход: {elapsed_ms} мс | токены вход/выход {input_tokens}/{output_tokens}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ручной диалог с агентом через OpenRouter.")
    parser.add_argument("--config", default="bare", help="Имя варианта или путь к YAML.")
    parser.add_argument("--model", required=True, help="Идентификатор модели OpenRouter.")
    parser.add_argument("--trace", action="store_true", help="Печатать события, время и токены.")
    parser.add_argument("--no-cache", action="store_true", help="Отключить кэш ответов.")
    parser.add_argument("--cache-dir", type=Path, default=Path("evals/cache"), help="Папка кэша.")
    parser.add_argument(
        "--workspace", type=Path, default=Path("."), help="Рабочая папка инструментов."
    )
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
        llm_client = CachedLLM(
            client=OpenAICompatLLM(model_name=args.model),
            model=args.model,
            cache_dir=args.cache_dir,
            enabled=not args.no_cache,
        )
        agent = build_agent(config, llm_client=llm_client, workspace=args.workspace)

        while True:
            text = input("Вы: ")
            if text.strip() == "/exit":
                return 0
            if not text.strip():
                continue
            trace_start = len(agent.trace)
            started = perf_counter()
            reply = agent.send(text)
            elapsed_ms = round((perf_counter() - started) * 1000)
            print(f"Агент: {reply}")
            if args.trace:
                _print_trace(agent.trace[trace_start:], elapsed_ms)
    except EOFError:
        return 0
    except KeyboardInterrupt:
        return 130
    except (OpenAIError, OSError, RuntimeError, ValueError, TypeError, ImportError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
