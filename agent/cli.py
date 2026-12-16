"""Ручной диалог с агентом через OpenRouter или AICrew."""

import argparse
import json
import sys
from contextlib import nullcontext
from dataclasses import asdict
from math import isfinite
from pathlib import Path
from time import perf_counter
from typing import TextIO

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    OpenAIError,
)
from prompt_toolkit import PromptSession

from agent.config import (
    SKILL_ALIASES,
    SKILL_REGISTRY,
    AgentConfig,
    ConfigError,
    build_agent,
    load_config,
)
from agent.llm import (
    AICREW_KEY,
    OPENROUTER_KEY,
    AICrewLLM,
    FakeLLM,
    IncompleteStreamError,
    OpenAICompatLLM,
)
from agent.tools import TOOL_REGISTRY
from agent.types import AgentProtocol, Event, ProviderCapacityError, Usage
from evals.cache import CachedLLM


def _total_usage(events: list[Event]) -> Usage | None:
    total = Usage()
    for event in events:
        if event.kind == "llm_client" and event.usage is None:
            return None
        if event.usage is not None:
            total.input_tokens += event.usage.input_tokens
            total.output_tokens += event.usage.output_tokens
    return total


def _usage_text(usage: Usage | None) -> str:
    if usage is None:
        return "токены вход/выход: нет данных"
    return f"токены вход/выход {usage.input_tokens}/{usage.output_tokens}"


def _format_trace(events: list[Event], elapsed_ms: int, usage: Usage | None) -> str:
    lines = []
    for event in events:
        parts = [f"[{event.kind}] {event.name}", event.status, f"{event.ms} мс"]
        if event.kind == "llm_client" or event.usage is not None:
            parts.append(_usage_text(event.usage))
        for key in (
            "role",
            "hook",
            "decision",
            "questions",
            "path",
            "outcome",
            "environment",
            "command",
            "diagnosis",
            "exit_code",
            "type",
        ):
            if key in event.data:
                value = " ".join(str(event.data[key]).split())[:120]
                parts.append(f"{key}={value}")
        if counts := event.data.get("tests"):
            parts.append(
                f"тестов {counts['total']}, прошло {counts['passed']}, падений {counts['failed']}, ошибок {counts['errors']}"
            )
        if event.data.get("truncated"):
            parts.append("вывод сокращён")
        if event.kind == "tool" and event.data.get("error"):
            parts.append(" ".join(event.data["error"].split())[:150])
        lines.append(" | ".join(parts))
    lines.append(f"Ход: {elapsed_ms} мс | {_usage_text(usage)}")
    return "\n".join(lines)


def _safe_event(event: Event, tools: list[str]) -> dict:
    data = {}
    name = event.name
    if event.kind == "tool":
        data.update(
            {
                k: event.data[k]
                for k in (
                    "environment",
                    "diagnosis",
                    "interpreter",
                    "command",
                    "working_directory",
                    "replaced",
                    "exit_code",
                    "outcome",
                    "tests",
                    "truncated",
                    "verified",
                    "bytes",
                )
                if k in event.data
            }
        )
    if event.kind == "skill":
        for key, allowed in (
            ("hook", ("before", "after")),
            ("decision", ("continue", "reply", "fallback")),
        ):
            if event.data.get(key) in allowed:
                data[key] = event.data[key]
        if isinstance(event.data.get("changed"), bool):
            data["changed"] = event.data["changed"]
    if event.kind == "llm_client" and event.data.get("role") == "skill":
        data["role"] = "skill"
    if event.kind == "tool" and name not in tools and name not in ("limit", "invalid_call"):
        name = "unknown_tool"
    return {
        "kind": event.kind,
        "name": name,
        "status": event.status,
        "ms": event.ms,
        "usage": asdict(event.usage) if event.usage is not None else None,
        "data": data,
    }


def _model_error(exc: Exception, provider: str) -> str:
    if isinstance(exc, ProviderCapacityError):
        return str(exc)
    key = AICREW_KEY if provider == "aicrew" else OPENROUTER_KEY
    if isinstance(exc, (APITimeoutError, TimeoutError)):
        return "Истекло время ожидания модели. Проверьте соединение или увеличьте --timeout."
    if isinstance(exc, (APIConnectionError, ConnectionError, IncompleteStreamError)):
        return "Сбой соединения с моделью. Проверьте сеть и доступность API, затем повторите."
    if isinstance(exc, APIStatusError):
        if exc.status_code in (401, 403):
            return f"Ошибка авторизации ({exc.status_code}). Проверьте {key} и доступ к модели."
        if exc.status_code == 429:
            return "Лимит запросов (429). Подождите и проверьте квоту провайдера."
        return f"Ошибка API ({exc.status_code}). Проверьте имя модели и доступность провайдера."
    if isinstance(exc, OpenAIError):
        return "Ошибка API. Проверьте доступность провайдера и параметры запуска."
    return f"Ход завершился ошибкой ({type(exc).__name__}). Подробности доступны с --trace."


def _dialogue(
    agent: AgentProtocol, args: argparse.Namespace, config: AgentConfig, trace_file: TextIO | None
) -> int:
    turn = 0
    previous: list[Event] = []
    session: PromptSession[str] | None = None
    if not args.json_stdio and sys.stdin.isatty() and sys.stdout.isatty():
        # Bracketed paste keeps embedded newlines in the editor until Enter.
        session = PromptSession()
    read = session.prompt if session else input
    while True:
        text = json.loads(input()) if args.json_stdio else read("Вы: ")
        if not args.json_stdio and text.strip() == "/paste":
            print("Вставьте текст. Для отправки введите /end на отдельной строке.")
            lines = []
            while (line := read("… ")) != "/end":
                lines.append(line)
            text = "\n".join(lines)
        if text.strip() == "/details":
            details = (
                "\n".join(
                    f"{e.name} · {key}\n{e.data[key]}"
                    for e in previous
                    if e.kind == "tool"
                    for key in ("stdout", "stderr", "error")
                    if e.data.get(key)
                )
                or "Нет вывода инструментов."
            )
            details = "".join(c for c in details if c.isprintable() or c in "\n\t")
            if args.json_stdio:
                print(json.dumps({"reply": None, "error": None, "trace": details}), flush=True)
            else:
                print(details)
            continue
        if text.strip() == "/exit":
            return 0
        if not text.strip():
            continue

        turn += 1
        trace_start = len(agent.trace)
        started = perf_counter()
        error = None
        reply = None
        try:
            reply = agent.send(text)
        except Exception as exc:  # noqa: BLE001 - Save the trace of any failed turn.
            error = _model_error(exc, args.provider)
        elapsed_ms = round((perf_counter() - started) * 1000)
        if reply is not None and not args.json_stdio:
            print(f"Агент: {reply}")

        previous = agent.trace[trace_start:]
        trace = ""
        if args.trace or trace_file is not None:
            events = previous
            usage = _total_usage(events)
            if trace_file is not None:
                record = {
                    "provider": args.provider,
                    "model": args.model,
                    "config": config.name,
                    "turn": turn,
                    "status": "error" if error is not None else "ok",
                    "ms": elapsed_ms,
                    "usage": asdict(usage) if usage is not None else None,
                    "events": [_safe_event(event, config.tools) for event in events],
                }
                trace_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                trace_file.flush()
            if args.trace:
                trace = _format_trace(events, elapsed_ms, usage)
                if not args.json_stdio:
                    print(trace)
        if args.json_stdio:
            frame = {"reply": reply, "error": error, "trace": trace}
            print(json.dumps(frame, ensure_ascii=False), flush=True)
            if error is not None:
                return 1
            continue
        if error is not None:
            print(f"Ошибка: {error}", file=sys.stderr)
            return 1


def _positive_timeout(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("ожидается положительное число секунд") from None
    if not isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("ожидается положительное число секунд")
    return seconds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Ручной диалог с агентом через OpenRouter или AICrew."
    )
    parser.add_argument("--json-stdio", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--tool",
        action="append",
        choices=sorted(TOOL_REGISTRY),
        default=[],
        help="Добавить инструмент к YAML на этот запуск. Можно повторять.",
    )
    parser.add_argument(
        "--skill",
        action="append",
        choices=sorted([*SKILL_REGISTRY, *SKILL_ALIASES]),
        default=[],
        help="Добавить скил к конфигурации. Можно указать несколько раз.",
    )
    parser.add_argument("--max-tool-calls", type=int, help="Лимит инструментов за ход")
    parser.add_argument("--config", default="bare", help="Имя варианта или путь к YAML.")
    parser.add_argument("--check-config", action="store_true", help="Проверить конфиг без API.")
    parser.add_argument("--provider", choices=("openrouter", "aicrew"), default="openrouter")
    parser.add_argument("--model", help="Идентификатор модели у выбранного провайдера.")
    parser.add_argument("--analysis-model", help="Отдельная модель для вызовов скилов.")
    parser.add_argument(
        "--analysis-no-reasoning",
        action="store_true",
        help="Отключить расширенные рассуждения при анализе через OpenRouter.",
    )
    parser.add_argument(
        "--timeout",
        type=_positive_timeout,
        metavar="SECONDS",
        help="Таймаут SDK (по умолчанию 60 с).",
    )
    parser.add_argument("--trace", action="store_true", help="Печатать события, время и токены.")
    parser.add_argument(
        "--trace-file", type=Path, metavar="PATH", help="Дописывать трассу ходов в JSONL."
    )
    parser.add_argument("--no-cache", action="store_true", help="Отключить кэш ответов.")
    parser.add_argument("--cache-dir", type=Path, default=Path("evals/cache"), help="Папка кэша.")
    parser.add_argument(
        "--workspace", type=Path, default=Path("."), help="Рабочая папка инструментов."
    )
    args = parser.parse_args(argv)
    if not args.check_config and (args.model is None or not args.model.strip()):
        parser.error("для диалога укажи --model")

    try:
        config = load_config(args.config, extra_skills=args.skill)
        if args.max_tool_calls is not None:
            if args.max_tool_calls < 1:
                raise ConfigError("--max-tool-calls должен быть положительным")
            config.max_tool_calls = args.max_tool_calls
        config.tools = list(dict.fromkeys([*config.tools, *args.tool]))
        if args.analysis_model is not None and (
            not args.analysis_model.strip() or not config.skills
        ):
            raise ConfigError("--analysis-model требует имя модели и конфиг со скилом.")
        if args.analysis_no_reasoning and (args.provider != "openrouter" or not config.skills):
            raise ConfigError("--analysis-no-reasoning требует OpenRouter и конфиг со скилом.")

        if args.check_config:
            build_agent(config, llm_client=FakeLLM([]), workspace=args.workspace)
            print(f"Вариант: {config.name}")
            print(f"Скилы: {', '.join(skill.name for skill in config.skills) or 'нет'}")
            print(f"Инструменты: {', '.join(config.tools) or 'нет'}")
            if config.tools:
                print(f"Рабочая папка: {args.workspace.resolve()}")
                print(f"Лимит вызовов на ход: {config.max_tool_calls}")
            return 0

        cache_enabled = not args.no_cache and not {
            "write_file",
            "run_python",
            "run_tests",
            "fix_source",
        }.intersection(config.tools)
        client_class = AICrewLLM if args.provider == "aicrew" else OpenAICompatLLM
        cache_dir = args.cache_dir / "aicrew" if args.provider == "aicrew" else args.cache_dir
        llm_client = CachedLLM(
            client=client_class(model_name=args.model, timeout=args.timeout),
            model=args.model,
            cache_dir=cache_dir,
            enabled=cache_enabled,
        )
        skill_llm_client = None
        analysis_model = args.analysis_model or args.model
        if args.analysis_no_reasoning:
            skill_llm_client = CachedLLM(
                client=OpenAICompatLLM(
                    model_name=analysis_model, timeout=args.timeout, disable_reasoning=True
                ),
                model=analysis_model,
                cache_dir=cache_dir / "analysis-no-reasoning",
                enabled=cache_enabled,
            )
        elif analysis_model != args.model:
            skill_llm_client = CachedLLM(
                client=client_class(model_name=analysis_model, timeout=args.timeout),
                model=analysis_model,
                cache_dir=cache_dir,
                enabled=cache_enabled,
            )
        agent = build_agent(
            config,
            llm_client=llm_client,
            skill_llm_client=skill_llm_client,
            workspace=args.workspace,
        )

        try:
            trace_file = args.trace_file.open("a", encoding="utf-8") if args.trace_file else None
        except OSError as exc:
            raise OSError(f"Не удалось открыть --trace-file: {exc}") from exc
        with trace_file if trace_file is not None else nullcontext():
            return _dialogue(agent, args, config, trace_file)
    except EOFError:
        return 0
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, ValueError, TypeError, ImportError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    except OpenAIError as exc:
        print(f"Ошибка: {_model_error(exc, args.provider)}", file=sys.stderr)
        return 1
