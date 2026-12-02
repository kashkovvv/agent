"""Тестовый клиент языковой модели и обёртка для трассировки вызовов."""

from collections import deque
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter

from agent.types import Event, LLMClient, LLMResponse, Message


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


class TracedLLM:
    def __init__(self, llm_client: LLMClient, trace: list[Event], model_name: str) -> None:
        self._llm_client = llm_client
        self._trace = trace
        self._model_name = model_name

    def complete(
        self,
        messages: list[Message],
        json_schema: dict | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        started = perf_counter()
        event = Event(kind="llm_client", name=self._model_name)

        try:
            response = self._llm_client.complete(
                messages,
                json_schema=json_schema,
                temperature=temperature,
            )
            event.usage = response.usage
            return response
        except Exception as exc:
            event.status = "error"
            event.data["error"] = str(exc)
            raise
        finally:
            event.ms = round((perf_counter() - started) * 1000)
            self._trace.append(event)
