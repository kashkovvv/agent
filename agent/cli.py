"""Ручной диалог с агентом через OpenRouter или AICrew."""

import argparse
import json
import sys
from contextlib import nullcontext
from dataclasses import asdict
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TextIO
from uuid import uuid4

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
    DEFAULT_TIMEOUT,
    OPENROUTER_KEY,
    AICrewLLM,
    FakeLLM,
    IncompleteStreamError,
    OpenAICompatLLM,
    provider_models,
)
from agent.permissions import Decision, parse_answer
from agent.progress import observer
from agent.tools import TOOL_REGISTRY
from agent.types import AgentProtocol, Event, ProviderCapacityError, Usage
from agent.workspaces import access, default_root, save_root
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
            "wait_ms",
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
                    "approval",
                    "wait_ms",
                    "setup_ms",
                    "encode_us",
                    "result_chars",
                    "execution_id",
                    "cancelled",
                    "duration_ms",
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
    if "context_chars" in event.data:
        data["context_chars"] = event.data["context_chars"]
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


class Console:
    def __init__(self, json_mode: bool):
        self.json_mode = json_mode

    def stage(self, kind: str, name: str, phase: str) -> None:
        if not self.json_mode and sys.stdin.isatty() and kind in ("skill", "tool"):
            print(f"  · {name} {phase}", flush=True)
        if self.json_mode and kind in ("skill", "tool"):
            print(json.dumps({"progress": name + " " + phase}), flush=True)

    def token(self, text: str) -> None:
        pass

    def approve(self, action: str, target: str) -> Decision:
        description = {
            "notes_main": "Прочитать основной источник и передать материал модели",
            "notes_reference": "Прочитать опору и передать материал модели",
            "save_notes": "Сохранить Markdown, TeX и собрать PDF",
            "write_file": "Создать файл проекта",
            "fix_source": "Добавить начальные данные в новый тест"
            if "test" in target.lower()
            else "Заменить реализацию после ошибки",
            "run_tests": "Подготовить .venv и запустить pytest без сети",
            "run_program": "Выполнить в изоляции",
        }.get(action, action)
        options = (
            "[да/нет]"
            if action == "fix_source"
            else f"Для всех {action} в этом проекте до конца сессии введите сессия. [да/нет/сессия]"
        )
        request_id = uuid4().hex
        question = f"{description} · {target!r} — разрешить? {options}"
        while True:
            if self.json_mode:
                print(json.dumps({"approval": question, "id": request_id}), flush=True)
                frame = json.loads(input())
                answer = (
                    frame.get("answer")
                    if isinstance(frame, dict) and frame.get("id") == request_id
                    else None
                )
            elif sys.stdin.isatty():
                answer = input(question + " ")
            else:
                return "deny"
            result = parse_answer(answer) if isinstance(answer, str) else None
            if result and not (result == "session" and action == "fix_source"):
                return result
            question = (
                f"{description} · {target!r}. Введите да (д, yes, y) или нет (н, no, n). " + options
            )


def _dialogue(
    agent: AgentProtocol, args: argparse.Namespace, config: AgentConfig, trace_file: TextIO | None
) -> int:
    session_id = uuid4().hex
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
        token = observer.set(Console(args.json_stdio))
        try:
            reply = agent.send(text)
        except Exception as exc:  # noqa: BLE001 - Save the trace of any failed turn.
            error = _model_error(exc, args.provider)
        finally:
            observer.reset(token)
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
                    "session_id": session_id,
                    "run_id": uuid4().hex,
                    "model": args.model,
                    "config": config.name,
                    "turn": turn,
                    "status": "error"
                    if error is not None
                    else (getattr(agent, "outcome", "ok") if config.name == "auto" else "ok"),
                    "ms": elapsed_ms,
                    "usage": asdict(usage) if usage is not None else None,
                    "events": [_safe_event(event, config.tools) for event in events],
                }
                trace_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                trace_file.flush()
            if args.trace and not (
                config.name == "auto"
                and args.json_stdio
                and all(e.kind == "llm_client" for e in events)
            ):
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
    parser.add_argument("--notes", metavar="ИСТОЧНИК",
                        help="Конспект страницы, аудио или видео в TeX и PDF. URL или путь в --workspace.")
    parser.add_argument("--reference", metavar="ОПОРА", help="Дополнительный источник для --notes")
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
    parser.add_argument("--config", default=None, help="Имя варианта или путь к YAML.")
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
        help=f"Таймаут SDK (по умолчанию {DEFAULT_TIMEOUT:g} с).",
    )
    parser.add_argument("--trace", action="store_true", help="Печатать события, время и токены.")
    parser.add_argument(
        "--trace-file", type=Path, metavar="PATH", help="Дописывать трассу ходов в JSONL."
    )
    parser.add_argument("--no-cache", action="store_true", help="Отключить кэш ответов.")
    parser.add_argument("--cache-dir", type=Path, default=Path("evals/cache"), help="Папка кэша.")
    parser.add_argument("--workspace", type=Path, help="Рабочая папка инструментов.")
    parser.add_argument("--access", choices=["none", "read", "write", "execute"])
    parser.add_argument("--ask", action="store_true", help="Подтверждать каждую запись и запуск")
    parser.add_argument("--save-root", type=Path, help="Сохранить корень проектов и выйти")
    parser.add_argument("--new-project", help="Создать проект внутри стандартного каталога")
    parser.add_argument(
        "--disable-skill", action="append", default=[], help="Исключить навык из AUTO"
    )
    parser.add_argument(
        "--list-models", action="store_true", help="Получить список моделей провайдера"
    )
    args = parser.parse_args(argv)
    if args.list_models:
        try:
            print("\n".join(provider_models(args.provider)))
        except (ValueError, OpenAIError, OSError) as exc:
            print(_model_error(exc, args.provider), file=sys.stderr)
            return 1
        return 0
    if args.reference is not None and args.notes is None:
        parser.error("--reference требует --notes")
    if args.notes is not None:
        from skills.notes import NotesJob

        if not args.notes.strip() or not (args.model or "").strip():
            parser.error("Укажите источник и --model. Список моделей доступен через --list-models.")
        if (args.access in {"none", "read"} or args.json_stdio or args.check_config
                or args.tool or args.skill or args.new_project or args.save_root):
            parser.error("Для --notes нужны запись и интерактивные подтверждения без других режимов.")
        token = observer.set(Console(False))
        try:
            folder = (args.workspace or Path.cwd()).expanduser().resolve(strict=True)
            factory = AICrewLLM if args.provider == "aicrew" else OpenAICompatLLM
            client = factory(model_name=args.model, timeout=args.timeout)
            job = NotesJob(folder, client, args.notes, args.reference)
            print(f"Конспект · {folder} · текст и кадры передаются {args.provider}/{args.model}")
            print(job.run())
            return 0 if job.result.get("pdf") else 1
        except (KeyboardInterrupt, EOFError):
            return 130
        except (OSError, RuntimeError, ValueError, TypeError, ImportError, OpenAIError) as exc:
            if isinstance(exc, ValueError) and "API_KEY" in str(exc):
                print(str(exc), file=sys.stderr)
            elif isinstance(exc, (FileNotFoundError, NotADirectoryError)):
                print("Проверьте папку --workspace.", file=sys.stderr)
            else:
                print(_model_error(exc, args.provider), file=sys.stderr)
            return 1
        finally:
            observer.reset(token)
    if args.save_root:
        save_root(args.save_root)
        print(default_root())
        return 0
    if not args.config:
        args.config = (
            "auto"
            if args.disable_skill
            or args.access is not None
            or (sys.stdin.isatty() and not args.skill and not args.tool)
            else "bare"
        )
    if args.access is None:
        if args.config == "auto" and not args.tool:
            args.access = "execute"
            args.ask = True
        else:
            args.access = "none"
    if not args.check_config and (args.model is None or not args.model.strip()):
        parser.error("для диалога укажи --model")

    try:
        from agent.catalog import CATALOG

        config = load_config(args.config, extra_skills=args.skill)
        if args.disable_skill:
            if config.name != "auto" or set(args.disable_skill) - CATALOG.keys():
                raise ConfigError("--disable-skill требует известный навык и auto")
            config.available = [k for k in CATALOG if k not in args.disable_skill]
        if args.max_tool_calls is not None:
            if args.max_tool_calls < 1:
                raise ConfigError("--max-tool-calls должен быть положительным")
            config.max_tool_calls = args.max_tool_calls
        config.tools = list(dict.fromkeys([*config.tools, *args.tool, *access(args.access)]))
        if args.access != "none" and config.name != "auto":
            raise ConfigError("--access требует auto")
        fresh = bool(args.new_project) or (
            config.name == "auto" and bool(config.tools) and args.workspace is None
        )
        if fresh and not args.check_config:
            from agent.workspaces import project

            args.workspace = project(default_root(), args.new_project or uuid4().hex, create=True)
        args.workspace = (args.workspace or Path(".")).expanduser().resolve()
        if config.name == "auto" and config.tools and not (fresh and args.check_config):
            from agent.runtime import project_root

            project_root(args.workspace)
        if args.ask and config.name != "auto":
            raise ConfigError("--ask требует конфигурацию auto")
        if args.analysis_model is not None and (
            not args.analysis_model.strip() or (not config.skills and config.name != "auto")
        ):
            raise ConfigError("--analysis-model требует имя модели и конфиг со скилом.")
        if args.analysis_no_reasoning and (args.provider != "openrouter" or not config.skills):
            raise ConfigError("--analysis-no-reasoning требует OpenRouter и конфиг со скилом.")

        if args.check_config:
            with TemporaryDirectory() if fresh else nullcontext() as folder:
                build_agent(config, llm_client=FakeLLM([]), workspace=folder or args.workspace)
            print(f"Вариант: {config.name}")

            if config.name == "auto":
                print(
                    "Автоматический выбор · "
                    + ", ".join(CATALOG if config.available is None else config.available)
                )
            else:
                print(f"Скилы: {', '.join(skill.name for skill in config.skills) or 'нет'}")
            print(f"Инструменты: {', '.join(config.tools) or 'нет'}")
            if config.tools:
                print(
                    "Рабочая папка: новый проект" if fresh else f"Рабочая папка: {args.workspace}"
                )
                print(f"Лимит вызовов на ход: {config.max_tool_calls}")
            return 0

        cache_enabled = (
            config.name != "auto"
            and not args.no_cache
            and not {
                "write_file",
                "run_python",
                "run_tests",
                "run_program",
                "fix_source",
            }.intersection(config.tools)
        )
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

        agent.ask = args.ask
        if args.json_stdio and fresh:
            print(json.dumps({"workspace": str(args.workspace)}), flush=True)
        if not args.json_stdio and sys.stdin.isatty():
            print(
                f"Harness · {args.provider}/{args.model} · навыки {analysis_model} · {args.workspace} · {', '.join(config.tools) or 'без инструментов'}"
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
