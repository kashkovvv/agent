"""Derive execution state from trusted tool records, independent of the draft."""

import re

from agent.types import Event

_BROWSER_ACTION_LABELS = {"browser_read": "Чтение страницы", "browser_screenshot": "Снимок страницы"}


def _pending_browser_errors(tools: list[Event]) -> list[Event]:
    """Only a successful repeat of the same approved operation can clear its error."""
    latest: dict[tuple[str, str], Event] = {}
    unknown: list[Event] = []
    for event in tools:
        if event.name not in _BROWSER_ACTION_LABELS:
            continue
        # This marker is set only after checking the operator's alias allowlist.
        target = event.data.get("browser_target")
        if isinstance(target, str) and target:
            latest[event.name, target] = event
        elif event.status != "ok":
            unknown.append(event)
    return [*unknown, *(event for event in latest.values() if event.status != "ok")]


def outcome(events: list[Event], draft: str) -> tuple[str, str]:
    if any(e.kind == "skill" and e.data.get("questions") for e in events):
        return "waiting", draft
    tools = [e for e in events if e.kind == "tool"]
    writes = [i for i, e in enumerate(tools) if e.data.get("verified")]
    runs = [
        i
        for i, e in enumerate(tools)
        if e.data.get("execution_id") or e.name in ("run_tests", "run_program")
    ]
    lines = [f"{path} · сохранено" for path in dict.fromkeys(tools[i].data["path"] for i in writes)]
    for i in runs:
        e = tools[i]
        data = e.data
        summary = data.get("tests") or {}
        line = f"{e.name} · {data.get('diagnosis', data.get('outcome', e.status))}"
        if "exit_code" in data:
            line += f" · exit {data['exit_code']}"
        if summary:
            line += f" · прошло {summary['passed']} из {summary['total']}"
        lines.append(line)
    stale = bool(writes and runs and writes[-1] > runs[-1])
    latest_checks = {(tools[i].name, tools[i].data.get("path")): i for i in runs}
    verified = any(
        tools[i].data.get("diagnosis") == "passed" and (not writes or i > writes[-1])
        for i in latest_checks.values()
    )
    partial = (
        any(
            e.name == "limit"
            or (e.kind == "llm_client" and e.status == "error" and e is events[-1])
            for e in events
        )
        or stale
        or bool(tools and tools[-1].status == "error")
        or any(tools[i].status == "error" for i in latest_checks.values())
    )
    browser_errors = _pending_browser_errors(tools)
    for event in browser_errors:
        partial = True
        alias = event.data.get("browser_target")
        target = f" ({alias})" if alias else ""
        lines.append(f"{_BROWSER_ACTION_LABELS[event.name]}{target}: не выполнено")
    if any(e.kind == "skill" and e.status == "error" for e in events):
        partial = True
        lines.append("Не все дополнительные проверки завершены")
    if not runs and any(e.kind == "skill" and e.name == "testing" for e in events):
        lines.append("Запуск тестов не подтверждён")
        draft = re.sub(
            r"(?im)^(\**)(?:Выполненные проверки|Проведённые проверки):",
            r"\1Предложенные проверки:",
            draft,
        )
    if stale:
        lines.append("Последние изменения не проверены")
    if not verified and re.search(
        r"(?i)all (?:\d+ )?tests (?:have )?passed|все (?:\d+ )?тест(?:ы|ов) (?:успешно )?(?:прошли|пройдены)|\b\d+ passed\b",
        draft,
    ):
        draft = "Итог тестов не подтверждён для текущей версии."
        partial = True
    if any(
        e.data.get("outcome") == "denied" and e.name not in _BROWSER_ACTION_LABELS for e in tools
    ) or any(e.data.get("outcome") == "denied" for e in browser_errors):
        partial = True
        lines.append("Действие отклонено")
    return ("partial" if partial else "done"), (
        "\n".join("> " + line for line in lines) + "\n\n" if lines else ""
    ) + draft


def action_scope(goal: str) -> str:
    """Distinguish an unchanged first test run from a global read-only request."""
    text = re.sub(r"без запуска (?:графического )?(?:интерфейса|окна|gui)\b", "", goal.casefold())
    return re.sub(
        r"(сначала (?:запусти|выполни) (?:этот |эти )?(?:тесты?|pytest)) без изменений(?=[^!?]{0,100}\bзатем (?:исправь|почини|измени)\b)",
        r"\1",
        text,
    )


def missing_actions(goal: str, events: list[Event]) -> str:
    """Only enforce explicit deliverables, never turn a question into a project."""
    text = action_scope(goal)
    if re.search(
        r"не (?:создавай|пиши|запускай|меняй)|только (?:ревью|объясни|чтение)|без (?:запуска|изменений)",
        text,
    ):
        return ""
    project = re.search(
        r"\b(?:создай|напиши|разработай)\b[^.?!\n]{0,90}(?:многофайлов|приложение|проект\b|кликк?ер|игру)",
        text,
    )
    save = re.search(
        r"\b(?:сохрани|создай|запиши)\b[^.?!\n]{0,65}(?:файл|документ|markdown|\.[a-z]{1,6}\b)",
        text,
    )
    checks = re.search(
        r"\b(?:запусти|выполни|прогони)\b[^.?!\n]{0,55}(?:тест|pytest|проверк|их\b)", text
    )
    writes = [i for i, e in enumerate(events) if e.data.get("verified")]
    runs = [
        i
        for i, e in enumerate(events)
        if e.data.get("execution_id") and e.data.get("environment") != "install_failed"
    ]
    if project and re.search(r"кликк?ер|игру|приложение", text):
        sources = [
            events[i].data
            for i in writes
            if events[i].data.get("path", "").endswith(".py")
            and "test" not in events[i].data["path"]
        ]
        latest = {item["path"]: item.get("entrypoint") for item in sources}
        if latest and not any(latest.values()):
            return "Нет точки входа приложения. Создай запускаемый main.py с вызовом интерфейса и защитой if __name__ == '__main__', проверь запуск и повтори тесты."
    if (save or project) and not writes:
        return "Не подтверждено создание файлов. Используй write_file."
    if project and "многофайлов" in text and len({events[i].data["path"] for i in writes}) < 2:
        return "Не подтверждено создание нескольких файлов."
    if (
        checks
        and runs
        and not any(
            events[i].name == "run_tests"
            or events[i].data.get("tests")
            or "test" in events[i].data.get("command", "").lower()
            for i in runs
        )
    ):
        return "Не подтверждён запуск тестов. Используй тестовый раннер проекта."
    if (project or checks) and (not runs or (writes and runs[-1] < writes[-1])):
        return "Нет проверки текущей версии. Выполни проверку через run_tests или run_program."
    if runs and events[runs[-1]].status == "error" and re.search("исправ|почини", text):
        return "Проверка не прошла. Изучи ошибку, исправь реализацию и проверь повторно."
    return ""
