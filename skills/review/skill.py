"""Read-only review of supplied code and files."""

from pathlib import Path

from agent.types import Continue, Turn
from skills._quality import CodeSkill


class ReviewSkill(CodeSkill):
    name = "review"
    option = "focus"
    allowed_tools = frozenset({"read_file"})
    idle_tool = "read_file"
    idle_message = "Файлы не читались"
    prompt_path = Path(__file__).with_name("prompts") / "review.md"

    def before(self, turn: Turn) -> Continue:
        self.prepare(turn)
        if focus := self.options.get("focus"):
            turn.notes.append(f"Приоритет ревью — {focus}.")
        return Continue()
