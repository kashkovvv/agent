"""Clarification hooks used by the agent configuration."""

import re
from dataclasses import dataclass, field

from agent.types import Continue, Reply, Skill, Turn
from skills.clarification.analyze import analyze
from skills.clarification.priority import select_questions


@dataclass
class Dialogue:
    request: str
    summary: str = ""
    asked: int = 0
    pending: list[str] = field(default_factory=list)
    answers: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    confirmation_notes: list[str] = field(default_factory=list)


def _assumption_key(text: str) -> str:
    """Ignore Markdown decoration while retaining operators such as the * in int*."""
    text = re.sub(r"(?<!\w)(\*\*|__|\*|_)(.+?)\1(?!\w)", r"\2", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    return " ".join(text.casefold().split()).rstrip(".")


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
        state.summary = result.summary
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

        assumptions: dict[str, str] = {}
        for detail in result.details:
            assumptions.setdefault(_assumption_key(detail.assumption), detail.assumption)
        state.assumptions = list(assumptions.values())
        notes = [
            f"Черновая формулировка задачи: {result.summary}",
            *state.answers,
            "Дай решение и перечисли самостоятельно принятые решения в блоке «Допущения».",
        ]
        if turn.state.get("previous_task"):
            notes.append(
                "Сверь формулировку с перепиской. Приоритет у сообщений пользователя. "
                "Если он меняет только язык или формат, сохрани предмет предыдущей задачи. "
                "При явной смене темы решай новую задачу. Если цель неясна, "
                "обозначь, чего не хватает, вместо произвольного примера."
            )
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
        if state and state.summary:
            turn.state["previous_task"] = state.summary
        else:
            turn.state.pop("previous_task", None)
        if not state or not state.assumptions:
            return reply

        # Preserve offsets so an example heading inside a code block never becomes the insertion point.
        prose = re.sub(
            r"(?ms)^ *(`{3,}|~{3,})[^\n]*\n.*?^ *\1[ \t]*$",
            lambda m: " " * len(m[0]),
            reply,
        )
        heading = re.search(
            r"(?im)^[ \t]*(?:#{1,6}[ \t]+)?[*_]*допущения[*_: \t]*$", prose
        )
        if heading is None:
            block = "\n".join(f"- {value}" for value in state.assumptions)
            return f"{reply.rstrip()}\n\nДопущения\n{block}"

        section = re.split(r"(?m)^ {0,3}#{1,6}[ \t]+", prose[heading.end():], maxsplit=1)[0]

        listed = {
            _assumption_key(re.sub(r"^\s*(?:[-*+] |\d+[.)] )", "", line))
            for line in section.splitlines()
        }
        missing = [value for value in state.assumptions if _assumption_key(value) not in listed]
        addition = "".join(f"\n- {value}" for value in missing)
        return reply[:heading.end()] + addition + reply[heading.end():]
