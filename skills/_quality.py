"""Shared input handling and per-turn tool evidence for code quality skills."""

from collections import Counter
from pathlib import Path

from agent.types import Skill, Turn


class CodeSkill(Skill):
    prompt_path: Path
    option: str
    idle_tool: str
    idle_message: str

    def __init__(self, **options) -> None:
        unknown = set(options) - {self.option}
        if unknown:
            raise ValueError(f"{self.name}: неизвестные настройки {', '.join(sorted(unknown))}")
        if self.option in options:
            value = options[self.option]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{self.name}.{self.option} должна быть непустой строкой")
        super().__init__(**options)
        self.prompt = self.prompt_path.read_text(encoding="utf-8").strip()

    def prepare(self, turn: Turn) -> None:
        turn.state["trace_start"] = len(turn.trace)
        turn.notes.append(self.prompt)
        if self.name == "testing" and "review" in turn.skills:
            turn.notes.append(
                "Объедини результаты в одном ответе. Сначала ревью, затем тесты, "
                "проверяющие найденные проблемы и важные границы. Не повторяй выводы."
            )
            return
        if "read_file" in turn.tools:
            turn.notes.append(
                "Изучи код из сообщения или прочитай указанные файлы через read_file. "
                "Пути задавай относительно рабочей папки. При ошибке сообщи, что недоступно."
            )
        else:
            turn.notes.append(
                "Чтение файлов выключено. Если есть только путь, попроси прислать код "
                "или включить чтение. Не пытайся обойти ограничение через Python."
            )

    def after(self, turn: Turn, reply: str) -> str:
        start = turn.state.pop("trace_start", len(turn.trace))
        if self.name == "review" and "testing" in turn.skills:
            return reply
        counts = Counter(
            (event.name, event.status) for event in turn.trace[start:] if event.kind == "tool"
        )
        lines = []
        for name, label in (
            ("read_file", "Чтение"),
            ("write_file", "Запись"),
            ("run_python", "Python"),
        ):
            ok, errors = counts[name, "ok"], counts[name, "error"]
            if ok or errors:
                lines.append(f"{label} — успешно {ok}, ошибок {errors}")
        if not (counts[self.idle_tool, "ok"] or counts[self.idle_tool, "error"]):
            lines.append(self.idle_message)
        if self.name == "testing" and "review" in turn.skills and not any(
            name == "read_file" for name, _ in counts
        ):
            lines.append("Файлы не читались")
        if counts["limit", "error"]:
            lines.append("Достигнут лимит вызовов")
        return "> Инструменты за ход · " + " · ".join(lines) + "\n\n" + reply
