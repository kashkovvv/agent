"""Run clarification cases and save the dialogues and metrics."""

import argparse
import csv
import json
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

from openai import OpenAIError

from agent.config import AgentConfig, build_agent, load_config
from agent.llm import OpenAICompatLLM, TracedLLM
from agent.types import LLMClient
from evals.cache import CachedLLM
from evals.case_loader import load_cases
from evals.case_types import RunResult, TestCase
from evals.judge import evaluate_dialogue
from evals.metrics import summarize_results
from evals.user_sim import CODE_BLOCK, LIMIT_REPLY, UserSimulator


def run_case(
    case: TestCase,
    config: AgentConfig,
    model: str,
    agent_llm: LLMClient,
    simulator_llm: LLMClient,
    judge_llm: LLMClient,
) -> tuple[RunResult, dict]:
    started = perf_counter()
    agent = build_agent(config, agent_llm)
    simulator = UserSimulator(case, TracedLLM(simulator_llm, agent.trace, "simulator"))
    user_text = case.prompt
    # Six turns also bound replies with neither code nor countable questions.
    for turn in range(6):
        print(f"  Агент: ход {turn + 1}, ожидание ответа…", flush=True)
        answer = agent.send(user_text)
        if user_text == LIMIT_REPLY or turn == 5:
            break
        if not CODE_BLOCK.search(answer):
            print("  Симулятор: подготовка ответа…", flush=True)
        reply = simulator.reply(answer)
        if reply is None:
            break
        user_text = reply

    print("  Судья: ожидание оценки…", flush=True)
    result = evaluate_dialogue(
        TracedLLM(judge_llm, agent.trace, "judge"), case, agent.history, model, config.name
    )
    usage = [event.usage for event in agent.trace if event.usage is not None]
    record = {
        **asdict(result),
        "dialogue": agent.history,
        "trace": [asdict(event) for event in agent.trace],
        "input_tokens": sum(item.input_tokens for item in usage),
        "output_tokens": sum(item.output_tokens for item in usage),
        "seconds": round(perf_counter() - started, 3),
    }
    return result, record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Прогон тест-кейсов через совместимый API.")
    parser.add_argument("--models", nargs="+", required=True, help="ID моделей агента.")
    parser.add_argument(
        "--configs",
        nargs="+",
        choices=["bare", "prompt_only", "clarification"],
        default=["bare", "prompt_only", "clarification"],
    )
    parser.add_argument("--judge-model", help="По умолчанию первая модель из --models.")
    parser.add_argument("--simulator-model", help="По умолчанию модель судьи.")
    parser.add_argument("--cases", nargs="+", metavar="ID", help="По умолчанию все кейсы.")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument(
        "--no-cache", action="store_true", help="Каждый раз запрашивать новый ответ."
    )
    parser.add_argument("--results-dir", type=Path, default=Path("evals/results"))
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats должен быть больше нуля")

    judge_model = args.judge_model or args.models[0]
    simulator_model = args.simulator_model or judge_model
    try:
        cases = load_cases()
        if args.cases:
            unknown = set(args.cases) - {case.id for case in cases}
            if unknown:
                parser.error(f"Неизвестные кейсы: {', '.join(sorted(unknown))}")
            cases = [case for case in cases if case.id in args.cases]
        configs = [load_config(name) for name in args.configs]
        clients = {
            name: CachedLLM(OpenAICompatLLM(name), name, enabled=not args.no_cache)
            for name in dict.fromkeys([*args.models, judge_model, simulator_model])
        }
        directory = args.results_dir / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        directory.mkdir(parents=True)
        print(f"Результаты: {directory}", flush=True)
        results = []
        with (directory / "runs.jsonl").open("w", encoding="utf-8") as runs:
            for model in args.models:
                for config in configs:
                    for case in cases:
                        for repeat in range(1, args.repeats + 1):
                            print(f"{model} / {config.name} / {case.id} / повтор {repeat}", flush=True)
                            result, record = run_case(
                                case,
                                config,
                                model,
                                clients[model],
                                clients[simulator_model],
                                clients[judge_model],
                            )
                            record.update(
                                repeat=repeat,
                                simulator_model=simulator_model,
                                judge_model=judge_model,
                                cache_enabled=not args.no_cache,
                            )
                            runs.write(json.dumps(record, ensure_ascii=False) + "\n")
                            runs.flush()
                            results.append(result)
                            print(f"  Готово за {record['seconds']} с", flush=True)

        rows = summarize_results(cases, results)
        with (directory / "summary.csv").open("w", encoding="utf-8", newline="") as summary:
            for stream, delimiter in [(summary, ","), (sys.stdout, "\t")]:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter=delimiter)
                writer.writeheader()
                writer.writerows(rows)
    except (OpenAIError, OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
        print(f"Ошибка прогона: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
