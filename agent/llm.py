"""Клиенты языковой модели, тестовые ответы и трассировка запросов."""

import os
from collections.abc import Callable, Iterable
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from time import perf_counter
from typing import TypedDict, Unpack, cast
from urllib.parse import urlsplit

from dotenv import dotenv_values
from openai import OpenAI, RateLimitError
from openai.types.chat import (
    ChatCompletionMessageParam,
    ChatCompletionToolChoiceOptionParam,
    ChatCompletionToolParam,
)
from openai.types.shared_params import ResponseFormatJSONSchema

from agent.progress import observer, stage
from agent.types import (
    Event,
    LLMClient,
    LLMResponse,
    Message,
    ProviderCapacityError,
    ToolLLMClient,
    ToolOptions,
    Usage,
)

DEFAULT_TIMEOUT = 180.0
OPENROUTER_KEY = "OPENROUTER_API_KEY"
AICREW_KEY = "AICREW_API_KEY"
OPENROUTER_URL = "https://openrouter.ai/api/v1"


class IncompleteStreamError(RuntimeError):
    """Поток закончился без завершающего чанка."""


def _create_sdk(
    base_url: str,
    key_name: str,
    client: OpenAI | None,
    timeout: float | None,
    settings: dict[str, str | None],
) -> OpenAI:
    retries = 0 if key_name == AICREW_KEY else 1
    if timeout is not None and (not isfinite(timeout) or timeout <= 0):
        raise ValueError("OPENAI_TIMEOUT должен быть положительным числом")
    if client is not None:
        if timeout is None:
            return client.with_options(max_retries=retries)
        return client.with_options(max_retries=retries, timeout=timeout)

    api_key = (settings.get(key_name) or "").strip()
    if not api_key:
        raise ValueError(f"Укажи {key_name} перед запуском агента")
    if timeout is None:
        timeout = float(settings.get("OPENAI_TIMEOUT") or DEFAULT_TIMEOUT)
    if not isfinite(timeout) or timeout <= 0:
        raise ValueError("OPENAI_TIMEOUT должен быть положительным числом")
    return OpenAI(
        base_url=base_url,
        api_key=api_key,
        max_retries=retries,
        timeout=timeout,
    )


def _api_settings() -> dict[str, str | None]:
    return {**dotenv_values(Path.cwd() / ".env"), **os.environ}


@dataclass
class LLMRequest:
    messages: list[Message]
    json_schema: dict | None
    temperature: float
    tools: list[dict] | None = None
    tool_choice: str | None = None


class FakeLLM:
    model = "fake"

    def __init__(
        self,
        responses: Iterable[LLMResponse | str] | Callable[[list[Message]], LLMResponse | str],
    ) -> None:
        self.calls: list[LLMRequest] = []
        self._respond = responses if callable(responses) else None
        self._responses = iter(()) if callable(responses) else iter(responses)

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
            response = self._respond(messages)
        else:
            try:
                response = next(self._responses)
            except StopIteration:
                raise RuntimeError("FakeLLM: подготовленные ответы закончились") from None
        return LLMResponse(response) if isinstance(response, str) else response


class TracedLLM:
    def __init__(
        self,
        llm_client: LLMClient,
        trace: list[Event],
        model_name: str | None = None,
        *,
        role: str | None = None,
    ) -> None:
        self._llm_client = llm_client
        self._trace = trace
        self._role = role
        self._model_name = (
            model_name
            if model_name is not None
            else getattr(llm_client, "model", type(llm_client).__name__)
        )

    def complete(
        self,
        messages: list[Message],
        json_schema: dict | None = None,
        temperature: float = 0.0,
        **tool_options: Unpack[ToolOptions],
    ) -> LLMResponse:
        stage(
            "llm_client",
            self._model_name,
            "analysis" if json_schema else self._role or "generation",
        )
        started = perf_counter()
        event = Event(kind="llm_client", name=self._model_name)
        if tool_options.get("tools") and any(
            t.get("function", {}).get("name", "").startswith("skill_")
            for t in tool_options.get("tools") or []
        ):
            event.data["context_chars"] = sum(len(str(m)) for m in messages)
        if self._role is not None:
            event.data["role"] = self._role

        try:
            if tool_options.get("tools") is None:
                tool_options.pop("tools", None)
            if tool_options.get("tool_choice") is None:
                tool_options.pop("tool_choice", None)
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
            event.data.update(error=str(exc), type=type(exc).__name__)
            raise
        except BaseException:
            event.status = "error"
            event.data["cancelled"] = True
            raise
        finally:
            event.ms = round((perf_counter() - started) * 1000)
            self._trace.append(event)


class _CompletionOptions(TypedDict, total=False):
    response_format: ResponseFormatJSONSchema
    extra_body: dict[str, object]
    tools: list[ChatCompletionToolParam]
    tool_choice: ChatCompletionToolChoiceOptionParam


def _structured_response_format(json_schema: dict) -> ResponseFormatJSONSchema:
    return {
        "type": "json_schema",
        "json_schema": {"name": "response", "schema": json_schema, "strict": True},
    }


def _completion_options(json_schema: dict | None, tool_options: ToolOptions) -> _CompletionOptions:
    options: _CompletionOptions = {}
    if json_schema is not None:
        options["response_format"] = _structured_response_format(json_schema)
    tools = tool_options.get("tools")
    tool_choice = tool_options.get("tool_choice")
    if tools:
        options["tools"] = cast(list[ChatCompletionToolParam], tools)
    if tool_choice is not None:
        options["tool_choice"] = cast(ChatCompletionToolChoiceOptionParam, tool_choice)
    return options


class OpenAICompatLLM:
    def __init__(
        self,
        model_name: str,
        *,
        timeout: float | None = None,
        client: OpenAI | None = None,
        disable_reasoning: bool = False,
    ) -> None:
        self.model = model_name
        settings = _api_settings()
        base_url = (settings.get("OPENAI_BASE_URL") or "").strip() or OPENROUTER_URL
        hostname = client.base_url.host if client is not None else urlsplit(base_url).hostname
        self._is_openrouter = hostname == "openrouter.ai"
        if disable_reasoning and not self._is_openrouter:
            raise ValueError("Отключение рассуждений доступно только через OpenRouter")
        self._disable_reasoning = disable_reasoning
        key_name = OPENROUTER_KEY if self._is_openrouter else "OPENAI_API_KEY"
        self._sdk_client = _create_sdk(base_url, key_name, client, timeout, settings)

    def complete(
        self,
        messages: list[Message],
        json_schema: dict | None = None,
        temperature: float = 0.0,
        **tool_options: Unpack[ToolOptions],
    ) -> LLMResponse:
        options = _completion_options(json_schema, tool_options)
        if self._is_openrouter and (json_schema is not None or options.get("tools")):
            options["extra_body"] = {"provider": {"require_parameters": True}}
        if self._disable_reasoning:
            options.setdefault("extra_body", {})["reasoning"] = {"enabled": False}

        completion = self._sdk_client.chat.completions.create(
            model=self.model,
            messages=cast(list[ChatCompletionMessageParam], messages),
            temperature=temperature,
            **options,
        )
        if not completion.choices:
            raise RuntimeError(f"OpenRouter вернул пустой список ответов для {self.model}")

        message = completion.choices[0].message
        text = message.content or getattr(message, "refusal", None) or ""
        if getattr(completion.choices[0], "finish_reason", None) in {"length", "content_filter"}:
            raise IncompleteStreamError("Незавершённый ответ модели")
        if (
            not isinstance(text, str)
            or not text.strip()
            and not getattr(message, "tool_calls", None)
        ):
            raise IncompleteStreamError("Пустой ответ модели")
        usage = None
        if completion.usage is not None:
            usage = Usage(
                input_tokens=completion.usage.prompt_tokens or 0,
                output_tokens=completion.usage.completion_tokens or 0,
            )

        return LLMResponse(
            text=text,
            usage=usage,
            tool_calls=[
                call.model_dump(exclude_none=True)
                for call in getattr(message, "tool_calls", None) or []
            ],
            reasoning_details=getattr(message, "reasoning_details", None) or [],
        )


class AICrewLLM:
    def __init__(
        self, model_name: str, *, timeout: float | None = None, client: OpenAI | None = None
    ) -> None:
        self.model = model_name
        self._sdk_client = _create_sdk(
            "https://aicrew.fun/v1", AICREW_KEY, client, timeout, _api_settings()
        )

    def complete(
        self,
        messages: list[Message],
        json_schema: dict | None = None,
        temperature: float = 0.0,
        **tool_options: Unpack[ToolOptions],
    ) -> LLMResponse:
        options = _completion_options(json_schema, tool_options)
        calls: dict[int, dict] = {}
        parts: list[str] = []
        usage = None
        finish_reason = None
        try:
            stream = self._sdk_client.chat.completions.create(
                model=self.model,
                messages=cast(list[ChatCompletionMessageParam], messages),
                temperature=temperature,
                stream=True,
                **options,
            )
        except RateLimitError as exc:
            if "requests running or waiting" not in exc.message.casefold():
                raise
            raise ProviderCapacityError(
                "Лимит запросов AICrew (429). По этому ключу уже выполняются или ждут два запроса. "
                "Дождитесь освобождения места и повторите."
            ) from exc

        with stream:
            for chunk in stream:
                if getattr(observer.get(), "cancelled", False):
                    stage("llm_client", self.model, "cancelled")
                if chunk.usage is not None:
                    usage = Usage(
                        chunk.usage.prompt_tokens or 0, chunk.usage.completion_tokens or 0
                    )
                if chunk.choices:
                    choice = chunk.choices[0]
                    if choice.delta.content:
                        parts.append(choice.delta.content)
                        if (
                            json_schema is None
                            and not options.get("tools")
                            and (listener := observer.get())
                        ):
                            listener.token(choice.delta.content)
                    for delta in getattr(choice.delta, "tool_calls", None) or []:
                        call = calls.setdefault(
                            delta.index,
                            {
                                "id": "",
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            },
                        )
                        if delta.id:
                            if call["id"] and call["id"] != delta.id:
                                raise IncompleteStreamError("AICrew изменил ID вызова инструмента")
                            call["id"] = delta.id
                        if delta.function:
                            call["function"]["name"] += delta.function.name or ""
                            call["function"]["arguments"] += delta.function.arguments or ""
                    if choice.finish_reason is not None:
                        finish_reason = choice.finish_reason

        if not calls and (finish_reason != "stop" or not "".join(parts).strip()):
            raise IncompleteStreamError("Пустой или незавершённый ответ AICrew")
        if finish_reason is None:
            raise IncompleteStreamError("Поток AICrew завершился без finish_reason")
        if (calls or finish_reason == "tool_calls") and (
            finish_reason not in ("stop", "tool_calls")
            or not calls
            or any(not c["id"] or not c["function"]["name"] for c in calls.values())
        ):
            raise IncompleteStreamError("AICrew вернул незавершённый вызов инструмента")
        return LLMResponse(
            text="".join(parts), usage=usage, tool_calls=[calls[i] for i in sorted(calls)]
        )


def provider_models(provider: str) -> list[str]:
    """Refresh only on operator request, keeping the offline presets usable."""
    import re

    factory = {"aicrew": AICrewLLM, "openrouter": OpenAICompatLLM}[provider]
    client = factory("catalog", timeout=5)._sdk_client
    with client:
        page = client.with_options(max_retries=0).models.list()
        ids = sorted({item.id for item in page.data if re.fullmatch(r"[\w.:/-]{1,150}", item.id)})
    if not ids:
        raise ValueError("Empty catalog")
    return ids
