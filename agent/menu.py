"""Пошаговое меню для запуска агента из терминала."""

import argparse
import os
import subprocess
import sys

from agent.config import AgentConfig, load_config

MULTI = "Несколько скилов"
SKILL_LABELS = {
    "clarification": "Уточнения",
    "review": "Ревью кода",
    "testing": "Тестирование",
}

MODELS = {
    "aicrew": (
        "nemo-think",
        "nemo-fast",
        "think",
        "k31pro",
        "inkling-2-mini",
        "inkling-2-small",
        "minimax-m3.1-flash",
        "glm-5.3-flash",
    ),
    "openrouter": ("nvidia/nemotron-3.5-super-vl:free",),
}
PROXY_VARIABLES = {
    "all_proxy",
    "http_proxy",
    "https_proxy",
}


def _choose(title: str, options: tuple[str, ...], default: str) -> str:
    print(f"\n{title}")
    numbered = {str(index): option for index, option in enumerate(options, start=1)}
    for index, option in numbered.items():
        print(f"  {index}. {option}")
    default_number = str(options.index(default) + 1)
    while True:
        answer = input(f"Выбор [{default_number}]: ").strip() or default_number
        if answer in numbered:
            return numbered[answer]
        print("Введите номер из списка.")


def _confirm(prompt: str, *, default: bool) -> bool:
    options = "Д/н" if default else "д/Н"
    while True:
        answer = input(f"{prompt} [{options}]: ").strip().casefold()
        if not answer:
            return default
        if answer in {"д", "да", "y", "yes"}:
            return True
        if answer in {"н", "нет", "n", "no"}:
            return False
        print("Введите «да» или «нет».")


def _required(prompt: str) -> str:
    while True:
        value = input(f"{prompt}: ").strip()
        if value:
            return value
        print("Введите значение.")


def _pick_config() -> tuple[str, AgentConfig, list[str]]:
    custom = "Другой YAML-файл"
    while True:
        name = _choose(
            "Конфиг",
            ("clarification", "prompt_only", "bare", custom, "testing", "review", MULTI),
            "clarification",
        )
        extra = []
        if name == MULTI:
            selected = [
                key
                for key, label in SKILL_LABELS.items()
                if _confirm(label, default=key != "review")
            ]
            if not selected:
                print("Выберите хотя бы один скил.")
                continue
            name, *extra = selected
        elif name == custom:
            name = _required("Путь к YAML")
        try:
            config = load_config(name, extra_skills=extra)
        except (OSError, ValueError) as exc:
            print(f"Не удалось загрузить конфиг. {exc}")
            continue
        return name, config, extra


def _pick_model(provider: str, *, analysis: bool = False) -> str:
    custom = "Ввести ID модели"
    same = "Та же модель, что для ответа"
    choices = (*MODELS[provider], custom)
    default = choices[0]
    if analysis:
        choices = (same, *choices)
        default = "nemo-fast" if provider == "aicrew" else same
    title = "Модель для уточнений" if analysis else "Модель для ответа"
    choice = _choose(title, choices, default)
    if choice == custom:
        return _required("ID модели")
    return "" if choice == same else choice


def _launch_settings() -> tuple[list[str], bool]:
    dialog = "Начать диалог"
    action = _choose("Агент", (dialog, "Проверить конфиг без API"), dialog)
    provider = _choose("Провайдер", ("AICrew", "OpenRouter"), "AICrew").lower()
    name, config, extra = _pick_config()
    args = ["--provider", provider, "--config", name]
    args.extend(f"--skill={key}" for key in extra)
    selected = {name, *extra}
    if selected & {"testing", "review"}:
        if _confirm("Разрешить чтение файлов", default=False):
            args.append("--tool=read_file")
        if _confirm("Разрешить просмотр каталогов", default=False):
            args.append("--tool=list_directory")
        if "testing" in selected:
            if _confirm("Разрешить создание файлов тестов", default=False):
                args.append("--tool=write_file")
            if _confirm("Разрешить запуск Python без песочницы", default=False):
                args.append("--tool=run_python")
    if config.tools or any(arg.startswith("--tool=") for arg in args):
        workspace = input("Рабочая папка инструментов [текущая]: ").strip()
        if workspace:
            args.append(f"--workspace={workspace}")
    if action != dialog:
        return [*args, "--check-config"], False

    args += ["--model", _pick_model(provider)]
    if any(skill.name == "clarification" for skill in config.skills):
        analysis_model = _pick_model(provider, analysis=True)
        if analysis_model:
            args += ["--analysis-model", analysis_model]
        if provider == "openrouter" and _confirm(
            "Отключить рассуждения при анализе", default=False
        ):
            args.append("--analysis-no-reasoning")

    if _confirm("Показывать трассу хода", default=True):
        args.append("--trace")
    cache = _confirm("Использовать кэш", default=True)
    if not cache:
        args.append("--no-cache")
    direct = _confirm("Подключиться напрямую, без прокси", default=provider == "aicrew")
    if _confirm("Настроить таймаут и файлы", default=False):
        for flag, prompt in [
            ("--timeout", "Таймаут в секундах [по умолчанию]"),
            ("--trace-file", "Путь к файлу трассы JSONL [пропустить]"),
        ]:
            value = input(f"{prompt}: ").strip()
            if value:
                args.append(f"{flag}={value}")
        if config.tools or any(arg.startswith("--tool=") for arg in args):
            limit = input("Лимит инструментов за ход [из конфига]: ").strip()
            if limit:
                args.append("--max-tool-calls=" + limit)
        if cache:
            cache_dir = input("Каталог кэша [по умолчанию]: ").strip()
            if cache_dir:
                args.append(f"--cache-dir={cache_dir}")
    print("\nВводите сообщения агенту. Для выхода наберите /exit.", flush=True)
    return args, direct


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Выбор настроек агента без ручного ввода флагов.")
    parser.parse_args(argv)
    try:
        args, direct = _launch_settings()
        env = (
            {key: value for key, value in os.environ.items() if key.lower() not in PROXY_VARIABLES}
            if direct
            else None
        )
        return subprocess.run(
            [sys.executable, "-m", "agent", *args], env=env, check=False
        ).returncode
    except EOFError:
        return 0
    except KeyboardInterrupt:
        print()
        return 130
    except OSError as exc:
        print(f"Не удалось запустить агента. {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
