"""Общие типы для клиентов языковых моделей и скилов агента."""

from dataclasses import dataclass, field
from typing import Literal, Protocol, TypedDict, Unpack

Message = dict


class ProviderCapacityError(RuntimeError):
    """Лимит провайдера применяется ко всем моделям на текущем ключе."""


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class LLMResponse:
    text: str
    usage: Usage | None = field(default_factory=Usage)
    tool_calls: list[dict] = field(default_factory=list)
    reasoning_details: list[dict] = field(default_factory=list)


class LLMClient(Protocol):
    def complete(
        self,
        messages: list[Message],
        json_schema: dict | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse: ...


class ToolOptions(TypedDict, total=False):
    tools: list[dict] | None
    tool_choice: str | None


class ToolLLMClient(LLMClient, Protocol):
    def complete(
        self,
        messages: list[Message],
        json_schema: dict | None = None,
        temperature: float = 0.0,
        **tool_options: Unpack[ToolOptions],
    ) -> LLMResponse: ...


@dataclass
class Event:
    kind: str
    name: str
    data: dict = field(default_factory=dict)
    ms: int = 0
    usage: Usage | None = None
    status: Literal["ok", "error"] = "ok"


@dataclass
class Turn:
    history: list[Message]
    user_text: str
    llm_client: LLMClient
    notes: list[str]
    state: dict
    trace: list[Event]
    fallback_llm_client: LLMClient | None = None
    tools: tuple[str, ...] = ()
    skills: tuple[str, ...] = ()
    evidence: list[Message] = field(default_factory=list)
    denied_tools: set[str] = field(default_factory=set)


@dataclass
class Reply:
    text: str
    data: dict = field(default_factory=dict)


@dataclass
class Continue:
    pass


class Skill:
    name = "base"
    order = 0
    protect_existing = False
    after_failure = ""

    def tool_policy(self, skills: tuple[str, ...]) -> frozenset[str] | None:
        return self.allowed_tools

    allowed_tools: frozenset[str] | None = None

    def __init__(self, **options) -> None:
        self.options = options

    def before(self, turn: Turn) -> Reply | Continue:
        return Continue()

    def after(self, turn: Turn, reply: str) -> str:
        return reply


class AgentProtocol(Protocol):
    history: list[Message]
    trace: list[Event]

    def send(self, text: str) -> str: ...
