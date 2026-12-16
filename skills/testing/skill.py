"""Prepare tests and distinguish generated examples from executed checks."""

from pathlib import Path

from agent.types import Continue, Turn
from skills._quality import CodeSkill


class TestingSkill(CodeSkill):
    name = "testing"
    protect_existing = True
    option = "framework"
    idle_tool = "run_python"
    idle_message = "Python не запускался"
    prompt_path = Path(__file__).with_name("prompts") / "testing.md"

    def before(self, turn: Turn) -> Continue:
        self.prepare(turn)
        if framework := self.options.get("framework"):
            turn.notes.append(f"Предпочтительный тестовый фреймворк — {framework}.")
        if "run_python" in turn.tools:
            turn.notes.append(
                "Самодостаточные проверки на Python выполни через run_python, если пользователь "
                "не запретил запуск. При ошибке различай сбой окружения и падение проверки. "
                "Не скрывай предыдущие ошибки после повторного запуска."
            )
        else:
            turn.notes.append("Запуск недоступен. Явно укажи, что тесты не запускались.")
        if "write_file" in turn.tools:
            turn.notes.append("Сохраняй тесты через write_file только по просьбе в отдельный файл.")
        return Continue()
