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
    asked_questions: set[str] = field(default_factory=set)
    pending: list[str] = field(default_factory=list)
    pending_list: str | None = None
    selected_lists: set[str] = field(default_factory=set)
    answers: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    confirmation_notes: list[str] = field(default_factory=list)


def _assumption_key(text: str) -> str:
    """Ignore Markdown decoration while retaining operators such as the * in int*."""
    text = re.sub(r"(?<!\w)(\*\*|__|\*|_)(.+?)\1(?!\w)", r"\2", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    return " ".join(text.casefold().split()).rstrip(".")


def _question_key(question: str) -> str:
    return " ".join(question.casefold().split()).rstrip(" ?!.")


def _list_topic(question: str) -> str:
    # Match the question with or without the examples and emphasis.
    stem = re.split(r"[(：:]", question, maxsplit=1)[0]
    return _question_key(re.sub(r"\bименно\b", "", stem, flags=re.IGNORECASE))


def _uses_std_sort(request: str) -> bool:
    return bool(re.search(r"(?<!\w)(?:std\s*::\s*sort|стд[ -]+сорт)(?!\w)", request, re.IGNORECASE))


class ClarificationSkill(Skill):
    name = "clarification"

    def before(self, turn: Turn) -> Reply | Continue:
        message = _question_key(turn.user_text)
        if message in {"привет", "здравствуйте", "hello", "hi"}:
            return Reply("Привет! Чем могу помочь?")
        if message in {"как дела", "как у тебя дела", "как ты", "привет, как дела"}:
            return Reply("Всё хорошо, спасибо! А у тебя?")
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
        if state.pending_list and message in {
            "все",
            "всё",
            "все перечисленные",
            "всё перечисленное",
            "все варианты",
        }:
            state.selected_lists.add(state.pending_list)
        result = analyze(turn, state.request)
        state.summary = result.summary
        choose_for_user = len(state.pending) == 1 and _question_key(turn.user_text) in {
            "а ты как думаешь",
            "как ты думаешь",
            "на твой выбор",
            "решай сам",
        }
        delegated_key = _question_key(state.pending[0]) if choose_for_user else None
        if state.pending:
            state.answers.append("\n".join([*state.pending, turn.user_text]))
            state.pending.clear()
            state.pending_list = None

        # A specific C++ API already determines the implementation language.
        cpp_sort = _uses_std_sort(state.request)
        details = []
        candidates = []
        seen = state.asked_questions.copy()
        security_questions: set[str] = set()
        for detail in result.details:
            key = _question_key(detail.question)
            if detail.security:
                if key in security_questions:
                    continue
                security_questions.add(key)
            else:
                if _list_topic(detail.question) in state.selected_lists:
                    continue
                if cpp_sort and re.match(
                    r"^(?:на каком языке|какой язык|язык$|(?:what|which) (?:programming )?language)",
                    key,
                ):
                    continue
                if key in seen and not (
                    detail.delegated or result.stop_questions or key == delegated_key
                ):
                    continue
            details.append(detail)
            if not detail.delegated and (detail.security or key != delegated_key):
                candidates.append(detail)
                seen.add(key)

        questions = select_questions(
            candidates,
            already_asked=state.asked,
            threshold=self.options.get("threshold", 8),
            max_questions=self.options.get("max_questions", 3),
            max_total=self.options.get("max_total", 5),
        )
        if questions and not (result.stop_questions or state.confirmation_notes):
            state.pending = [" ".join(d.question.split()).rstrip("?") + "?" for d in questions]
            if len(questions) == 1 and not questions[0].security:
                topic = _list_topic(state.pending[0])
                exclusive = re.search(
                    r"\b(один из|только один|ровно один|взаимоисключающие|либо)\b",
                    state.pending[0],
                    re.IGNORECASE,
                )
                if (
                    not exclusive
                    and re.search(r"\b(операции|функции|возможности|методы|форматы)\b", topic)
                    and re.search(r"[(：:].*[,;]", state.pending[0])
                ):
                    state.pending_list = topic
            state.asked_questions.update(map(_question_key, state.pending))
            state.asked += len(questions)
            return Reply("\n".join(f"{i}. {q}" for i, q in enumerate(state.pending, 1)))

        assumptions: dict[str, str] = {}
        for detail in details:
            assumptions.setdefault(_assumption_key(detail.assumption), detail.assumption)
        state.assumptions = list(assumptions.values())
        notes = [
            f"Черновая формулировка задачи: {result.summary}",
            *state.answers,
            (
                "Дай решение. Добавь блок «Допущения» только для существенных решений, "
                "которые пришлось принять самостоятельно. Не повторяй требования пользователя."
            ),
        ]
        if state.selected_lists:
            notes.append(
                "Ответ «все» относится ко всем перечисленным в соответствующем вопросе "
                "вариантам. Реализуй их все, не добавляя неназванных требований."
            )
        if cpp_sort:
            notes.append("Для std::sort используй C++, если пользователь не уточнил иначе.")
        if state.asked_questions:
            notes.append(
                "Учитывай ответы на заданные вопросы. Если пользователь просит твоё мнение, "
                "выбери подходящий вариант и объясни выбор. Не повторяй тот же вопрос."
            )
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
