"""Opt-in live diagnostics for the auto loop, temporary fixtures only."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from agent.config import build_agent, load_config
from agent.llm import AICrewLLM
from agent.progress import observer
from agent.workspaces import access


class Fixture:
    def stage(self, kind, name, phase):
        print(kind, name, phase, flush=True)

    def token(self, text):
        pass

    def approve(self, action, target):
        return action == "fix_source" and target == "calc.py"


def run(key):
    with TemporaryDirectory() as temp:
        path = Path(temp)
        cfg = load_config("auto")
        cfg.tools = access("execute")
        a = build_agent(
            cfg, AICrewLLM("nemo-fast"), skill_llm_client=AICrewLLM("nemo-fast"), workspace=path
        )

        def send(text):
            start = len(a.trace)
            print(key, text)
            answer = a.send(text)
            print(a.outcome, answer[:350])
            for event in a.trace[start:]:
                if event.kind == "tool":
                    print(
                        event.name,
                        event.status,
                        event.data.get("path"),
                        event.data.get("exit_code"),
                        event.data.get("diagnosis"),
                        event.data.get("tests"),
                    )
            return answer

        if key == "chat":
            send("Привет!")
            send("Что такое FFT? В двух предложениях.")
            assert all(e.kind == "llm_client" for e in a.trace)
        if key == "notes":
            send(
                "Структурируй заметки в виде списка и сохрани их в notes.md. Во вторник защита, в среду встреча с командой."
            )
            assert "защит" in (path / "notes.md").read_text().lower()
        if key == "clarify":
            send("Составь программу мероприятия. Сначала уточни у меня ключевые требования.")
            assert a.outcome == "waiting"
            send(
                "Встреча двух команд по 5 человек на час, цель — знакомство. Остальное реши сам, дай план сразу."
            )
            assert a.outcome == "done"
        if key == "review":
            src = path / "calc.py"
            test = path / "test_calc.py"
            src.write_text("def add(a,b): return a-b")
            test.write_text("from calc import add\ndef test_add(): assert add(2,3)==5")
            send("Проведи ревью calc.py, ничего не меняй. add должна складывать числа.")
            assert "a-b" in src.read_text()
            send(
                "Исправь найденный дефект в calc.py. Сначала запусти существующий pytest и прочитай код, после исправления повтори тест. Не меняй тесты."
            )
            assert [e.data.get("exit_code") for e in a.trace if e.name == "run_tests"] == [1, 0]
            assert "==5" in test.read_text()
        if key == "calc":
            send(
                "Создай в этой папке модуль calc.py с функцией add(a,b) для целых чисел. Сохрани файл test_calc.py с двумя проверками pytest для 2+3 и -1+1. Запусти pytest. Ответь кратко."
            )
            assert any(e.data.get("diagnosis") == "passed" for e in a.trace)
        print("PASS", key, flush=True)


if __name__ == "__main__":
    observer.set(Fixture())
    failures = []
    for key in sys.argv[1:]:
        try:
            run(key)
        except Exception as exc:  # noqa: BLE001 - record each live failure independently
            print("FAIL", key, type(exc).__name__)
            failures.append(key)
    sys.exit(bool(failures))
