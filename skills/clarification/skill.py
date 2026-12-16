"""Clarification hooks used by the agent configuration."""

import re
from dataclasses import dataclass, field

from agent.types import Continue, Reply, Skill, Turn
from skills.clarification.analyze import Analysis, Detail, analyze
from skills.clarification.priority import select_questions


@dataclass
class Dialogue:
    request: str
    summary: str = ""
    count: int = 0
    asked: dict[str, str] = field(default_factory=dict)
    assumptions: list[str] = field(default_factory=list)
    confirmation_notes: list[str] = field(default_factory=list)


def _assumption_key(text: str) -> str:
    """Ignore Markdown decoration while retaining operators such as the * in int*."""
    text = re.sub(r"(?<!\w)(\*\*|__|\*|_)(.+?)\1(?!\w)", r"\2", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    return " ".join(text.casefold().split()).rstrip(".")


def _key(text: str) -> str:
    return " ".join(text.casefold().split()).rstrip(" ?!.")


def _decisions(result: Analysis, state: Dialogue) -> list[Detail]:
    """Merge duplicate proposals and keep explicit conflicts eligible for clarification."""
    decisions: dict[str, Detail] = {}
    seen = {_key(q) for q in state.asked.values()}
    for item in result.details:
        key = _key(item.key)
        repeated = key in state.asked or _key(item.question) in seen
        if repeated and item.status == "open" and not item.security and not result.stop_questions:
            continue
        previous = decisions.get(key)
        if previous is None or (item.security, item.status != "open", item.priority) > (
            previous.security,
            previous.status != "open",
            previous.priority,
        ):
            decisions[key] = item
    return list(decisions.values())


def _candidates(decisions: list[Detail]) -> list[Detail]:
    # Separate decisions can still have identical wording. Charge only one question.
    unique: dict[str, Detail] = {}
    for item in decisions:
        if item.status == "delegated":
            continue
        key = _key(item.question)
        previous = unique.get(key)
        if previous is None or (item.security, item.priority) > (
            previous.security,
            previous.priority,
        ):
            unique[key] = item
    return list(unique.values())


def _notes(state: Dialogue) -> list[str]:
    notes = [
        f"Черновая формулировка задачи: {state.summary}",
        (
            "Сверь её с перепиской. Приоритет у последних требований пользователя. "
            "Сохрани предмет задачи при изменении отдельных условий. "
            "Учитывай ответы и не повторяй вопросы. Для порученных тебе решений "
            "объясни выбор. Не выдавай известные требования за допущения."
        ),
    ]
    if state.assumptions:
        notes.append(
            "Перечисли самостоятельные решения в блоке «Допущения»:\n"
            + "\n".join(f"- {value}" for value in state.assumptions)
        )
    return notes


class ClarificationSkill(Skill):
    name = "clarification"

    def before(self, turn: Turn) -> Reply | Continue:
        state: Dialogue = turn.state.get("dialogue") or Dialogue(turn.user_text)
        result = analyze(
            turn, state.request, asked=state.asked, confirming=bool(state.confirmation_notes)
        )
        if result.intent == "chat":
            return Reply(result.summary)
        if result.intent == "new_task":
            state = Dialogue(turn.user_text)
        if result.intent == "confirm":
            turn.notes.extend(state.confirmation_notes)
            return Continue()

        turn.state["dialogue"] = state
        state.summary = result.summary
        decisions = _decisions(result, state)
        if not result.stop_questions and not state.confirmation_notes:
            questions = select_questions(
                _candidates(decisions),
                already_asked=state.count,
                threshold=self.options.get("threshold", 8),
                max_questions=self.options.get("max_questions", 3),
                max_total=self.options.get("max_total", 5),
            )
            if questions:
                lines = []
                for i, question in enumerate(questions, 1):
                    text = " ".join(question.question.split()).rstrip("?") + "?"
                    state.asked[_key(question.key)] = text
                    lines.append(f"{i}. {text}")
                state.count += len(lines)
                return Reply("\n".join(lines))

        assumptions: dict[str, str] = {}
        for detail in decisions:
            assumptions.setdefault(_assumption_key(detail.assumption), detail.assumption)
        state.assumptions = list(assumptions.values())
        notes = _notes(state)
        if (
            self.options.get("confirm_summary")
            and state.count
            and not state.confirmation_notes
            and not result.stop_questions
        ):
            state.confirmation_notes = notes
            return Reply(f"{state.summary}\n\nВсё верно?")
        turn.notes.extend(notes)
        return Continue()

    def after(self, turn: Turn, reply: str) -> str:
        state: Dialogue | None = turn.state.pop("dialogue", None)
        if state and state.summary:
            turn.state["previous_task"] = state.summary
        if not state or not state.assumptions:
            return reply

        # Preserve offsets so an example heading inside a code block never becomes the insertion point.
        prose = re.sub(
            r"(?ms)^ *(`{3,}|~{3,})[^\n]*\n.*?^ *\1[ \t]*$",
            lambda m: " " * len(m[0]),
            reply,
        )
        heading = re.search(r"(?im)^[ \t]*(?:#{1,6}[ \t]+)?[*_]*допущения[*_: \t]*$", prose)
        if heading is None:
            block = "\n".join(f"- {value}" for value in state.assumptions)
            return f"{reply.rstrip()}\n\nДопущения\n{block}"

        section = re.split(r"(?m)^ {0,3}#{1,6}[ \t]+", prose[heading.end() :], maxsplit=1)[0]

        listed = {
            _assumption_key(re.sub(r"^\s*(?:[-*+] |\d+[.)] )", "", line))
            for line in section.splitlines()
        }
        missing = [value for value in state.assumptions if _assumption_key(value) not in listed]
        addition = "".join(f"\n- {value}" for value in missing)
        return reply[: heading.end()] + addition + reply[heading.end() :]
