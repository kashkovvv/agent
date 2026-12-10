"""Клиенты языковой модели, тестовые ответы и трассировка запросов."""

import os
from collections import deque
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter
from typing import Literal, TypedDict, Unpack, cast

from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam, ChatCompletionToolParam
from openai.types.shared_params import ResponseFormatJSONSchema

from agent.types import Event, LLMClient, LLMResponse, Message, ToolLLMClient, ToolOptions, Usage


@dataclass
class LLMRequest:
    messages: list[Message]
    json_schema: dict | None
    temperature: float
    tools: list[dict] | None = None
    tool_choice: Literal["none"] | None = None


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
        **tool_options: Unpack[ToolOptions],
    ) -> LLMResponse:
        self.calls.append(
            LLMRequest(
                messages=deepcopy(messages),
                json_schema=deepcopy(json_schema),
                temperature=temperature,
                tools=deepcopy(tool_options.get("tools")),
                tool_choice=tool_options.get("tool_choice"),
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
        **tool_options: Unpack[ToolOptions],
    ) -> LLMResponse:
        started = perf_counter()
        event = Event(kind="llm_client", name=self._model_name)

        try:
            response = cast(ToolLLMClient, self._llm_client).complete(
                messages,
                json_schema=json_schema,
                temperature=temperature,
                **tool_options,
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
    tools: list[ChatCompletionToolParam]
    tool_choice: Literal["none"]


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
        **tool_options: Unpack[ToolOptions],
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
        if "tools" in tool_options:
            options["tools"] = cast(list[ChatCompletionToolParam], tool_options["tools"])
        if "tool_choice" in tool_options:
            options["tool_choice"] = tool_options["tool_choice"]
        if options:
            options["extra_body"] = {"provider": {"require_parameters": True}}

        completion = self._sdk_client.chat.completions.create(
            model=self.model,
            messages=cast(list[ChatCompletionMessageParam], messages),
            temperature=temperature,
            **options,
        )
        if not completion.choices:
            raise RuntimeError(f"OpenRouter вернул пустой список ответов для {self.model}")

        message = completion.choices[0].message
        usage = Usage()
        if completion.usage is not None:
            usage = Usage(
                input_tokens=completion.usage.prompt_tokens,
                output_tokens=completion.usage.completion_tokens,
            )

        return LLMResponse(
            text=message.content or "",
            usage=usage,
            tool_calls=[
                call.model_dump(exclude_none=True)
                for call in getattr(message, "tool_calls", None) or []
            ],
            reasoning_details=getattr(message, "reasoning_details", None) or [],
        )
