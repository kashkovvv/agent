from collections import deque
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass

from agent.types import LLMResponse, Message


@dataclass
class LLMRequest:
    messages: list[Message]
    json_schema: dict | None
    temperature: float


class FakeLLM:
    def __init__(
        self,
        responses: list[LLMResponse] | Callable[[list[Message]], LLMResponse],
    ) -> None:
        self._responses: deque[LLMResponse] = deque()
        self._respond: Callable[[list[Message]], LLMResponse] | None = None
        self.calls: list[LLMRequest] = []

        if callable(responses):
            self._respond = responses
        else:
            self._responses.extend(responses)

    def complete(
        self,
        messages: list[Message],
        json_schema: dict | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        self.calls.append(
            LLMRequest(
                messages=deepcopy(messages),
                json_schema=deepcopy(json_schema),
                temperature=temperature,
            )
        )

        if self._respond is not None:
            return self._respond(messages)

        if not self._responses:
            raise RuntimeError("FakeLLM: подготовленные ответы закончились")

        return self._responses.popleft()
