"""Structured analysis of the current request and dialogue."""

import json
from dataclasses import dataclass
from pathlib import Path

from openai import APITimeoutError, OpenAIError, RateLimitError

from agent.types import Event, ProviderCapacityError, Turn
from skills.clarification.priority import MissingDetail

PROMPT = Path(__file__).with_name("prompts") / "analyze.md"


@dataclass(frozen=True)
class Detail(MissingDetail):
    assumption: str = ""
    key: str = ""
    status: str = "open"


@dataclass
class Analysis:
    summary: str
    details: list[Detail]
    stop_questions: bool
    intent: str
    denied: tuple[str, ...] = ()


def _object(fields: dict) -> dict:
    return {
        "type": "object",
        "properties": fields,
        "required": list(fields),
        "additionalProperties": False,
    }


_INTENTS = ["task", "new_task", "chat", "confirm"]
_STATUSES = ["open", "unanswered", "delegated", "conflict", "resolved"]
_FIELDS = {
    "key": {"type": "string"},
    "status": {"type": "string", "enum": _STATUSES},
    **{key: {"type": "string"} for key in ("description", "question", "assumption")},
    **{
        key: {"type": "integer", "minimum": 0, "maximum": 3}
        for key in ("impact", "rework", "answer_cost")
    },
    "security": {"type": "boolean"},
}
SCHEMA = _object(
    {
        "intent": {"type": "string", "enum": _INTENTS},
        "summary": {"type": "string"},
        "details": {"type": "array", "items": _object(_FIELDS)},
        "stop_questions": {"type": "boolean"},
    }
)


def _parse(raw: str, *, confirming: bool, restricted: tuple[str, ...] = ()) -> Analysis:
    data = json.loads(raw)
    denied = []
    if isinstance(data, dict):
        for name in restricted:
            granted = data.pop("allow_" + name, None)
            if type(granted) is not bool:
                raise ValueError(f"Expected boolean allow_{name}")
            if not granted:
                denied.append(name)
    if not isinstance(data, dict) or set(data) != set(SCHEMA["required"]):
        raise ValueError("Invalid analysis fields")
    if not isinstance(data["summary"], str) or not data["summary"].strip():
        raise ValueError("Expected a non-empty task summary")
    if type(data["stop_questions"]) is not bool or not isinstance(data["details"], list):
        raise ValueError("Invalid question policy or details list")
    if data["intent"] == "confirm" and not confirming:
        raise ValueError("No confirmation requested")
    if data["intent"] not in _INTENTS:
        raise ValueError("Invalid intent")
    if data["intent"] in ("chat", "confirm") and data["details"]:
        raise ValueError("Unexpected decisions outside a task")
    details = []
    for item in data["details"]:
        if not isinstance(item, dict) or set(item) != set(_FIELDS):
            raise ValueError("Invalid detail fields")
        for key in ("key", "description", "question", "assumption"):
            if (
                item["status"] == "resolved"
                and key in {"question", "assumption"}
                and item[key] == ""
            ):
                continue
            if not isinstance(item[key], str) or not item[key].strip():
                raise ValueError(f"Expected non-empty {key}")
        if type(item["security"]) is not bool or item["status"] not in _STATUSES:
            raise ValueError("Invalid security flag or decision status")
        details.append(Detail(**item))
    return Analysis(data["summary"], details, data["stop_questions"], data["intent"], tuple(denied))


def analyze(
    turn: Turn,
    request: str,
    *,
    asked: dict[str, str] | None = None,
    confirming: bool = False,
) -> Analysis:
    restricted = tuple(
        t
        for t in turn.tools
        if t in {"write_file", "run_python", "run_tests", "fix_source", "run_program"}
    )
    schema = _object(
        {**SCHEMA["properties"], **{"allow_" + t: {"type": "boolean"} for t in restricted}}
    )
    history = turn.history
    if history and history[0] == {"role": "user", "content": request}:
        # The opening message is already included as request.
        history = history[1:]
    context: dict[str, object] = {"request": request, "history": history}
    if len(turn.skills) > 1 or turn.tools:
        context["skills"] = turn.skills
        context["tools"] = turn.tools
    if asked:
        context["asked"] = asked
    if confirming:
        context["confirming"] = True
    if turn.state.get("previous_task"):
        context["previous_task"] = turn.state["previous_task"]
    messages = [
        {"role": "system", "content": PROMPT.read_text(encoding="utf-8")},
        {
            "role": "user",
            "content": json.dumps(context, ensure_ascii=False),
        },
    ]
    try:
        response = turn.llm_client.complete(messages, json_schema=schema)
    except (ProviderCapacityError, APITimeoutError, RateLimitError, TimeoutError):
        raise
    except (OpenAIError, OSError, RuntimeError, ValueError):
        if turn.fallback_llm_client is None:
            raise
    else:
        try:
            return _parse(response.text, confirming=confirming, restricted=restricted)
        except ValueError as exc:
            messages.append({"role": "user", "content": f"Исправь ответ по схеме: {exc}"})

    retry_client = turn.fallback_llm_client or turn.llm_client
    if turn.fallback_llm_client is not None:
        turn.trace.append(Event(kind="skill", name="clarification", data={"decision": "fallback"}))
    response = retry_client.complete(messages, json_schema=schema)
    try:
        return _parse(response.text, confirming=confirming, restricted=restricted)
    except ValueError as exc:
        raise ValueError(f"Invalid clarification analysis after two attempts: {exc}") from exc
