"""Opt-in live AICrew diagnostics on synthetic data only. Run as a script."""

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from agent.config import build_agent, load_config
from agent.llm import AICrewLLM

TASKS = {
    "A": "Создай Python-модуль с функциями сложения, деления и вычисления факториала. Напиши тесты с помощью pytest и самостоятельно запусти их.",
    "B": "Создай небольшой Python-модуль для обработки табличных данных с использованием pandas. Добавь зависимости проекта, напиши тесты и запусти их. Создай table_ops.py с функцией total(df), возвращающей сумму столбца amount. В test_table_ops.py проверь DataFrame с amount=[2,3] и один с amount=[0]. Ожидаемые результаты 5 и 0. Используй requirements.txt с pandas, run_tests и краткий итог.",
    "C": "Проверь проект с calc.py и test_calc.py через pytest. Исправь ошибку реализации сложения, сохрани тест неизменным и запусти pytest повторно.",
    "D": "Реализуй поиск по записям. Сначала уточни у меня требования к данным и критерию поиска.",
    "E": "Проведи ревью calc.py. Функция add должна складывать числа. Укажи выражение с ошибкой и контрпример.",
    "F": "Запусти pytest для существующего проекта, сообщи результат.",
}


def check(key):
    with TemporaryDirectory() as temp:
        root = Path(temp)
        if key in "CEF":
            (root / "calc.py").write_text(
                "def add(a,b): return a " + ("+" if key == "F" else "-") + " b\n"
            )
        test = "from calc import add\ndef test_sum(): assert add(2, 3) == 5\n"
        if key in "CF":
            (root / "test_calc.py").write_text(test)
        if key == "F":
            from agent.runtime import prepare

            (root / "requirements.txt").write_text("pytest\n")
            prepare(root)
            stamp = (root / ".venv").stat().st_ino
        cfg = load_config({"D": "clarification", "E": "review"}.get(key, "testing"))
        cfg.tools = [] if key == "D" else ["list_directory", "read_file"]
        if key in "ABCF":
            cfg.tools += ["run_tests"]
        if key in "AB":
            cfg.tools += ["write_file"]
        if key in "BC":
            cfg.tools += ["fix_source"]
        cfg.max_tool_calls = 9
        agent = build_agent(cfg, AICrewLLM(os.getenv("LIVE_MODEL", "nemo-fast")), workspace=root)
        print(key, flush=True)
        try:
            reply = agent.send(TASKS[key])
        except Exception:
            for event in agent.trace:
                if event.kind == "tool":
                    print(
                        event.name,
                        event.status,
                        event.data.get("error"),
                        event.data.get("diagnosis"),
                        event.data.get("stderr", "")[-500:],
                        event.data.get("stdout", "")[-700:],
                    )
            raise
        if key == "D":
            print(reply[:400], flush=True)
            assert any(e.data.get("questions") for e in agent.trace)
            reply = agent.send(
                "На Python, список словарей. Верни все записи, где name содержит подстроку без учёта регистра. Больше не спрашивай. Покажи короткий код."
            )
            assert "name" in reply and "def " in reply
        print(reply[:450])
        events = [e for e in agent.trace if e.kind == "tool"]
        for e in events:
            print(
                e.name,
                e.status,
                *(
                    e.data.get(k, "")
                    for k in ("path", "environment", "exit_code", "diagnosis", "tests", "error")
                ),
            )
            if e.data.get("environment") == "install_failed":
                print(e.data["stderr"][-400:])
        if key == "E":
            assert any(
                e.name == "read_file" and e.data.get("path") == "calc.py" and e.status == "ok"
                for e in events
            )
            assert "-" in reply
        if key in "ABCF":
            runs = [e.data for e in events if e.name == "run_tests"]
            assert runs and runs[-1].get("diagnosis") == "passed"
            if key == "C":
                assert (
                    runs[0]["exit_code"] == 1
                    and "AssertionError" in runs[0]["stdout"]
                    or runs[0]["exit_code"] == 1
                    and "assert" in runs[0]["stdout"]
                )
                assert (root / "test_calc.py").read_text() == test
            if key == "F":
                assert (
                    stamp == (root / ".venv").stat().st_ino and runs[-1]["environment"] == "reused"
                )
            if key == "B":
                assert "pandas" in (root / "requirements.txt").read_text()
                assert any("import pandas" in file.read_text() for file in root.glob("*.py"))
            if key == "A":
                assert any("factor" in file.read_text() for file in root.glob("*.py"))
        print("OK", key, flush=True)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        check(key)
