"""Clarification hooks used by the agent configuration."""

import re
from dataclasses import dataclass, field

from agent.types import Continue, Reply, Skill, Turn
from skills.clarification.analyze import analyze
from skills.clarification.priority import select_questions


@dataclass
class Dialogue:
    request: str
    asked: int = 0
    pending: list[str] = field(default_factory=list)
    answers: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    confirmation_notes: list[str] = field(default_factory=list)


class ClarificationSkill(Skill):
    name = "clarification"

    def before(self, turn: Turn) -> Reply | Continue:
        state: Dialogue = turn.state.setdefault("dialogue", Dialogue(turn.user_text))
        if state.confirmation_notes and turn.user_text.strip(" .!").casefold() in {
            "да",
            "всё верно",
            "все верно",
            "верно",
            "ок",
            "yes",
            "ok",
        }:
            turn.notes.extend(state.confirmation_notes)
            return Continue()
        result = analyze(turn, state.request)
        if state.pending:
            state.answers.append("\n".join([*state.pending, turn.user_text]))
            state.pending.clear()

        questions = select_questions(
            (detail for detail in result.details if not detail.delegated),
            already_asked=state.asked,
            threshold=self.options.get("threshold", 8),
            max_questions=self.options.get("max_questions", 3),
            max_total=self.options.get("max_total", 5),
        )
        if questions and not (result.stop_questions or state.confirmation_notes):
            state.pending = [" ".join(d.question.split()).rstrip("?") + "?" for d in questions]
            state.asked += len(questions)
            return Reply("\n".join(f"{i}. {q}" for i, q in enumerate(state.pending, 1)))

        state.assumptions = list(dict.fromkeys(d.assumption for d in result.details))
        notes = [
            result.summary,
            *state.answers,
            "Дай решение и перечисли самостоятельно принятые решения в блоке «Допущения».",
        ]
        if state.assumptions:
            notes.append(
                "Прими и перечисли в блоке «Допущения»:\n"
                + "\n".join(f"- {value}" for value in state.assumptions)
            )
        if (
            self.options.get("confirm_summary")
            and state.asked
            and not state.confirmation_notes
            and not result.stop_questions
        ):
            state.confirmation_notes = notes
            return Reply(f"{result.summary}\n\nВсё верно?")
        turn.notes.extend(notes)
        return Continue()

    def after(self, turn: Turn, reply: str) -> str:
        state: Dialogue | None = turn.state.pop("dialogue", None)
        if state and state.assumptions:
            prose = re.sub(r"(?ms)^ *(\x60{3,}|~{3,})[^\n]*\n.*?^ *\1[ \t]*$", "", reply)
            if not re.search(r"(?im)^\s*(?:#{1,6}\s+)?[*_]*допущения[*_: ]*\s*$", prose):
                block = "\n".join(f"- {value}" for value in state.assumptions)
                return f"{reply.rstrip()}\n\nДопущения\n{block}"
        return reply
