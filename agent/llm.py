"""Клиенты языковой модели, тестовые ответы и трассировка запросов."""

import os
from collections import deque
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter
from typing import TypedDict, cast

from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam
from openai.types.shared_params import ResponseFormatJSONSchema

from agent.types import Event, LLMClient, LLMResponse, Message, Usage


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


class _CompletionOptions(TypedDict, total=False):
    response_format: ResponseFormatJSONSchema
    extra_body: dict[str, object]


class OpenAICompatLLM:
    def __init__(self, model_name: str) -> None:
        api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            raise ValueError("Укажи OPENROUTER_API_KEY перед запуском агента")

        self.model = model_name
        self._sdk_client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
            max_retries=1,
        )

    def complete(
        self,
        messages: list[Message],
        json_schema: dict | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        options: _CompletionOptions = {}
        if json_schema is not None:
            options["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "response",
                    "schema": json_schema,
                    "strict": True,
                },
            }
            options["extra_body"] = {"provider": {"require_parameters": True}}

        completion = self._sdk_client.chat.completions.create(
            model=self.model,
            messages=cast(list[ChatCompletionMessageParam], messages),
            temperature=temperature,
            **options,
        )
        if not completion.choices:
            raise RuntimeError(f"OpenRouter вернул пустой список ответов для {self.model}")

        text = completion.choices[0].message.content or ""
        usage = Usage()
        if completion.usage is not None:
            usage = Usage(
                input_tokens=completion.usage.prompt_tokens,
                output_tokens=completion.usage.completion_tokens,
            )

        return LLMResponse(text=text, usage=usage)
