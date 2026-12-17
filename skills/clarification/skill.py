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
    attempts: dict[str, int] = field(default_factory=dict)
    resolved: set[str] = field(default_factory=set)
    assumptions: list[str] = field(default_factory=list)
    protected: bool = False
    confirmation_notes: list[str] = field(default_factory=list)


def _assumption_key(text: str) -> str:
    """Ignore Markdown decoration while retaining operators such as the * in int*."""
    text = re.sub(r"(?<!\w)(\*\*|__|\*|_)(.+?)\1(?!\w)", r"\2", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"\s+(?:—|–|-)\s+|:\s+", " — ", text)
    return " ".join(text.casefold().split()).rstrip(".,;:!?")


def _key(text: str) -> str:
    return _assumption_key(text).strip()


def _decisions(result: Analysis, state: Dialogue) -> list[Detail]:
    """Merge duplicate proposals and keep explicit conflicts eligible for clarification."""
    decisions: dict[str, Detail] = {}
    seen = {_key(q) for q in state.asked.values()}
    state.resolved.update(_key(d.key) for d in result.details if d.status == "resolved")
    for item in result.details:
        key = _key(item.key)
        if item.status == "conflict":
            state.resolved.discard(key)
        elif key in state.resolved:
            continue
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


def _candidates(decisions: list[Detail], state: Dialogue) -> list[Detail]:
    # Separate decisions can still have identical wording. Charge only one question.
    unique: dict[str, Detail] = {}
    for item in decisions:
        if item.status == "delegated":
            continue
        key = _key(item.question)
        if state.attempts.get(_key(item.key), 0) >= 2 or (
            item.status == "unanswered" and key in {_key(q) for q in state.asked.values()}
        ):
            continue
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
            "Применяй эти решения, если они согласуются с запросом. Блок «Допущения» добавит скил, не дублируй его:\n"
            + "\n".join(f"- {value}" for value in state.assumptions)
        )
    return notes


class ClarificationSkill(Skill):
    name = "clarification"
    order = -100

    def __init__(self, **options) -> None:
        for key, value in options.items():
            if key == "confirm_summary" and isinstance(value, bool):
                continue
            if (
                key in {"threshold", "max_questions", "max_total"}
                and type(value) is int
                and value >= 0
            ):
                continue
            raise ValueError(f"clarification: некорректная настройка {key}")
        super().__init__(**options)

    def before(self, turn: Turn) -> Reply | Continue:
        required = turn.state.pop("_required_contract", {})
        state: Dialogue = turn.state.get("dialogue") or Dialogue(turn.user_text)
        if "dialogue" not in turn.state and "completed" in turn.state:
            prior: Dialogue = turn.state["completed"]
            state.asked = prior.asked.copy()
            state.attempts = prior.attempts.copy()
            state.resolved = prior.resolved.copy()
            state.count = prior.count
        # Default to read-only if analysis fails or permissions remain ambiguous.
        turn.denied_tools.update(
            {"write_file", "run_python", "run_tests", "fix_source", "run_program"}
        )
        if required:
            if "dialogue" not in turn.state:
                state = Dialogue(turn.user_text)
            max_now = min(self.options.get("max_questions", 3),
                          self.options.get("max_total", 5) - state.count)
            chosen = [(key, entry[1]) for key, entry in required.items()
                      if key not in state.asked][:max(0, max_now)]
            if chosen:
                turn.state["dialogue"] = state
                state.summary = turn.user_text
                lines = []
                for i, (key, question) in enumerate(chosen, 1):
                    state.asked[key] = question
                    state.attempts[key] = 1
                    lines.append(f"{i}. {question}")
                state.count += len(chosen)
                return Reply("\n".join(lines), {"questions": len(chosen)})

        result = analyze(
            turn, state.request, asked=state.asked, confirming=bool(state.confirmation_notes)
        )
        turn.denied_tools = set(result.denied)
        if result.intent == "chat":
            return Reply(result.summary)
        if result.intent == "new_task":
            turn.state.clear()
            state = Dialogue(turn.user_text)
        if result.intent == "confirm":
            if state.protected:
                turn.denied_tools.update(
                    {"write_file", "run_python", "run_tests", "fix_source", "run_program"}
                )
            turn.notes.extend(state.confirmation_notes)
            return Continue()

        turn.state["dialogue"] = state
        state.summary = result.summary
        decisions = _decisions(result, state)
        if not result.stop_questions and not state.confirmation_notes:
            questions = select_questions(
                _candidates(decisions, state),
                already_asked=state.count,
                threshold=self.options.get("threshold", 8),
                max_questions=self.options.get("max_questions", 3),
                max_total=self.options.get("max_total", 5),
            )
            if questions:
                lines = []
                for i, question in enumerate(questions, 1):
                    text = " ".join(question.question.split()).rstrip("?") + "?"
                    key = _key(question.key)
                    state.asked[key] = text
                    state.attempts[key] = state.attempts.get(key, 0) + 1
                    lines.append(f"{i}. {text}")
                state.count += len(lines)
                return Reply("\n".join(lines), {"questions": len(lines)})

        assumptions: dict[str, str] = {}
        for detail in decisions:
            if detail.security:
                continue
            assumptions.setdefault(_assumption_key(detail.assumption), detail.assumption)
        state.assumptions = list(assumptions.values())
        notes = _notes(state)
        if result.stop_questions or state.count >= self.options.get("max_total", 5):
            notes.append("Не задавай больше вопросов. Обозначь ограничения результата.")
        state.protected = any(d.security for d in decisions)
        if state.protected:
            turn.denied_tools.update(
                {"write_file", "run_python", "run_tests", "fix_source", "run_program"}
            )
            notes.append("Нет подтверждения прав. Не выполняй действия, требующие этих прав.")
        if (
            self.options.get("confirm_summary")
            and state.count
            and state.count < self.options.get("max_total", 5)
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
            turn.state["completed"] = state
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
