"""Model clients and per-call tracing."""

import os
from collections.abc import Callable, Iterable
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import TypedDict, cast

from dotenv import load_dotenv
from openai import OpenAI
from openai.types.chat import (
    ChatCompletionMessageParam,
    ChatCompletionToolChoiceOptionParam,
    ChatCompletionToolParam,
)
from openai.types.shared_params import ResponseFormatJSONSchema

from agent.types import Event, LLMClient, LLMResponse, Message, ToolLLMClient, Usage


@dataclass
class LLMRequest:
    messages: list[Message]
    json_schema: dict | None
    temperature: float
    tools: list[dict] | None
    tool_choice: str | None


class FakeLLM:
    model = "fake"

    def __init__(
        self, responses: Iterable[LLMResponse | str] | Callable[[list[Message]], LLMResponse | str]
    ) -> None:
        self.calls: list[LLMRequest] = []
        self._respond = responses if callable(responses) else None
        self._responses = iter(()) if callable(responses) else iter(responses)

    def complete(
        self,
        messages: list[Message],
        json_schema: dict | None = None,
        temperature: float = 0.0,
        *,
        tools: list[dict] | None = None,
        tool_choice: str | None = None,
    ) -> LLMResponse:
        request = LLMRequest(messages, json_schema, temperature, tools, tool_choice)
        self.calls.append(deepcopy(request))
        if self._respond is not None:
            response = self._respond(messages)
        else:
            try:
                response = next(self._responses)
            except StopIteration:
                raise RuntimeError(f"FakeLLM: no response for request {len(self.calls)}") from None
        return LLMResponse(response) if isinstance(response, str) else response


class TracedLLM:
    def __init__(self, client: LLMClient, trace: list[Event], model: str | None = None) -> None:
        self.client = client
        self.trace = trace
        self.model = model if model is not None else getattr(client, "model", type(client).__name__)

    def complete(
        self,
        messages: list[Message],
        json_schema: dict | None = None,
        temperature: float = 0.0,
        *,
        tools: list[dict] | None = None,
        tool_choice: str | None = None,
    ) -> LLMResponse:
        started = perf_counter()
        event = Event("llm", self.model)
        try:
            if tools is None and tool_choice is None:
                response = self.client.complete(
                    messages, json_schema=json_schema, temperature=temperature
                )
            else:
                response = cast(ToolLLMClient, self.client).complete(
                    messages,
                    json_schema=json_schema,
                    temperature=temperature,
                    tools=tools,
                    tool_choice=tool_choice,
                )
            event.usage = response.usage
            return response
        except Exception as exc:
            event.data = {"error": str(exc), "type": type(exc).__name__}
            raise
        finally:
            event.ms = round((perf_counter() - started) * 1000)
            self.trace.append(event)


class _CompletionOptions(TypedDict, total=False):
    response_format: ResponseFormatJSONSchema
    tools: Iterable[ChatCompletionToolParam]
    tool_choice: ChatCompletionToolChoiceOptionParam
    extra_body: dict[str, object]


class OpenAICompatLLM:
    def __init__(self, model: str, *, client: OpenAI | None = None) -> None:
        self.model = model
        if client is None:
            load_dotenv(Path.cwd() / ".env", override=False)
            base_url = (
                os.environ.get("OPENAI_BASE_URL", "").strip() or "https://openrouter.ai/api/v1"
            )
            key_name = (
                "OPENROUTER_API_KEY"
                if base_url.rstrip("/") == "https://openrouter.ai/api/v1"
                else "OPENAI_API_KEY"
            )
            api_key = os.environ.get(key_name, "").strip()
            if not api_key and key_name == "OPENAI_API_KEY":
                api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
            if not api_key:
                raise ValueError(f"Set {key_name} to use the model API")
            timeout = float(os.environ.get("OPENAI_TIMEOUT", "180"))
            if timeout <= 0:
                raise ValueError("OPENAI_TIMEOUT must be greater than zero")
            client = OpenAI(
                base_url=base_url,
                api_key=api_key,
                max_retries=1,
                timeout=timeout,
            )
        else:
            client = client.with_options(max_retries=1)
        self.client = client
        self.is_openrouter = self.client.base_url.host == "openrouter.ai"

    def complete(
        self,
        messages: list[Message],
        json_schema: dict | None = None,
        temperature: float = 0.0,
        *,
        tools: list[dict] | None = None,
        tool_choice: str | None = None,
    ) -> LLMResponse:
        options: _CompletionOptions = {}
        if json_schema is not None:
            options["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "response", "schema": json_schema, "strict": True},
            }
        if tools:
            options["tools"] = cast(Iterable[ChatCompletionToolParam], tools)
        if tool_choice is not None:
            options["tool_choice"] = cast(ChatCompletionToolChoiceOptionParam, tool_choice)
        if self.is_openrouter and (json_schema is not None or tools):
            options["extra_body"] = {"provider": {"require_parameters": True}}

        response = self.client.chat.completions.create(
            model=self.model,
            messages=cast(Iterable[ChatCompletionMessageParam], messages),
            temperature=temperature,
            **options,
        )
        if not response.choices:
            raise RuntimeError(f"OpenRouter returned no choices for {self.model}")
        message = response.choices[0].message
        usage = response.usage
        return LLMResponse(
            text=message.content or message.refusal or "",
            usage=Usage(usage.prompt_tokens or 0, usage.completion_tokens or 0)
            if usage
            else Usage(),
            tool_calls=[call.model_dump(exclude_none=True) for call in message.tool_calls or []],
            reasoning_details=getattr(message, "reasoning_details", None) or [],
        )
