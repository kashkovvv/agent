from functools import partial
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
from openai import AuthenticationError, DefaultHttpxClient, InternalServerError, OpenAI

from agent.llm import AICrewLLM, FakeLLM, IncompleteStreamError, OpenAICompatLLM, TracedLLM
from agent.types import Event, LLMClient, LLMResponse, Message, Usage
from evals.cache import CachedLLM


def test_fake_llm_returns_responses_in_order() -> None:
    first = LLMResponse(text="Первый ответ", usage=Usage())
    second = LLMResponse(text="Второй ответ", usage=Usage())
    llm_client: LLMClient = FakeLLM([first, second])
    messages: list[Message] = [{"role": "user", "content": "Привет"}]

    assert llm_client.complete(messages) == first
    assert llm_client.complete(messages) == second


def test_fake_llm_raises_when_responses_run_out() -> None:
    llm_client = FakeLLM([LLMResponse(text="Ответ", usage=Usage())])

    llm_client.complete([{"role": "user", "content": "Первый запрос"}])

    with pytest.raises(RuntimeError, match="ответы закончились"):
        llm_client.complete([{"role": "user", "content": "Второй запрос"}])


def test_fake_llm_keeps_a_snapshot_of_the_request() -> None:
    llm_client = FakeLLM([LLMResponse(text="{}", usage=Usage())])
    messages: list[Message] = [{"role": "user", "content": "Привет"}]
    schema = {"type": "object"}

    llm_client.complete(messages, json_schema=schema, temperature=0.25)

    messages[0]["content"] = "Изменённый текст"
    schema["type"] = "string"

    assert len(llm_client.calls) == 1
    request = llm_client.calls[0]
    assert request.messages == [{"role": "user", "content": "Привет"}]
    assert request.json_schema == {"type": "object"}
    assert request.temperature == 0.25


def test_fake_llm_can_compute_responses_from_messages() -> None:
    def respond(messages: list[Message]) -> LLMResponse:
        text = messages[-1]["content"]
        return LLMResponse(text=text.upper(), usage=Usage())

    llm_client = FakeLLM(respond)

    first = llm_client.complete([{"role": "user", "content": "привет"}])
    second = llm_client.complete([{"role": "user", "content": "пока"}])

    assert first.text == "ПРИВЕТ"
    assert second.text == "ПОКА"
    assert len(llm_client.calls) == 2


def test_traced_llm_records_duration_and_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    timestamps = iter([1.0, 1.012])
    monkeypatch.setattr("agent.llm.perf_counter", lambda: next(timestamps))

    response = LLMResponse(text="Готово", usage=Usage(input_tokens=12, output_tokens=4))
    fake_llm_client = FakeLLM([response])
    trace: list[Event] = []
    traced_llm_client = TracedLLM(
        llm_client=fake_llm_client,
        trace=trace,
        model_name="test-model",
    )
    messages: list[Message] = [{"role": "user", "content": "Привет"}]

    assert traced_llm_client.complete(messages) is response
    assert fake_llm_client.calls[0].messages == messages
    assert trace == [
        Event(kind="llm_client", name="test-model", ms=12, usage=response.usage, status="ok")
    ]


def test_traced_llm_records_failed_call(monkeypatch: pytest.MonkeyPatch) -> None:
    timestamps = iter([1.0, 1.007])
    monkeypatch.setattr("agent.llm.perf_counter", lambda: next(timestamps))

    trace: list[Event] = []
    llm_client = TracedLLM(llm_client=FakeLLM([]), trace=trace, model_name="test-model")

    with pytest.raises(RuntimeError, match="ответы закончились"):
        llm_client.complete([{"role": "user", "content": "Привет"}])

    assert trace == [
        Event(
            kind="llm_client",
            name="test-model",
            data={"error": "FakeLLM: подготовленные ответы закончились", "type": "RuntimeError"},
            ms=7,
            status="error",
        )
    ]


def test_openrouter_client_returns_text_and_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    sdk_client = Mock()
    sdk_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Готово"))],
        usage=SimpleNamespace(prompt_tokens=12, completion_tokens=4),
    )
    sdk_factory = Mock(return_value=sdk_client)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr("agent.llm.OpenAI", sdk_factory)

    llm_client: LLMClient = OpenAICompatLLM(model_name="example/model")
    messages: list[Message] = [{"role": "user", "content": "Привет"}]

    response = llm_client.complete(messages, temperature=0.25)

    sdk_factory.assert_called_once_with(
        base_url="https://openrouter.ai/api/v1",
        api_key="test-key",
        max_retries=1,
        timeout=180.0,
    )
    sdk_client.chat.completions.create.assert_called_once_with(
        model="example/model",
        messages=messages,
        temperature=0.25,
    )
    assert response == LLMResponse(text="Готово", usage=Usage(input_tokens=12, output_tokens=4))


def test_openrouter_client_sends_json_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    sdk_client = Mock()
    sdk_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"answer": "Да"}'))],
        usage=None,
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr("agent.llm.OpenAI", Mock(return_value=sdk_client))

    llm_client: LLMClient = OpenAICompatLLM(model_name="example/model")
    messages: list[Message] = [{"role": "user", "content": "Ответь в JSON."}]
    schema: dict = {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
        "additionalProperties": False,
    }

    response = llm_client.complete(messages, json_schema=schema)

    sdk_client.chat.completions.create.assert_called_once_with(
        model="example/model",
        messages=messages,
        temperature=0.0,
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "response", "schema": schema, "strict": True},
        },
        extra_body={"provider": {"require_parameters": True}},
    )
    assert response == LLMResponse(text='{"answer": "Да"}', usage=None)


@pytest.mark.parametrize("final_status", [200, 503])
def test_openrouter_retries_temporary_error_once(
    monkeypatch: pytest.MonkeyPatch, final_status: int
) -> None:
    transport_package = DefaultHttpxClient.__bases__[0].__module__.split(".")[0]
    http = import_module(transport_package)
    requests: list[object] = []

    def respond_to_request(request: object):
        requests.append(request)
        status = 503 if len(requests) == 1 else final_status
        if status == 503:
            return http.Response(
                503,
                headers={"retry-after-ms": "1"},
                json={"error": {"message": "Временно недоступно"}},
            )
        return http.Response(
            200,
            json={
                "id": "test-completion",
                "object": "chat.completion",
                "created": 1,
                "model": "example/model",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Готово"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    messages: list[Message] = [{"role": "user", "content": "Привет"}]

    with DefaultHttpxClient(
        transport=http.MockTransport(respond_to_request), trust_env=False
    ) as http_client:
        monkeypatch.setattr("agent.llm.OpenAI", partial(OpenAI, http_client=http_client))
        llm_client = OpenAICompatLLM(model_name="example/model")

        if final_status == 200:
            assert llm_client.complete(messages).text == "Готово"
        else:
            with pytest.raises(InternalServerError, match="Временно недоступно"):
                llm_client.complete(messages)

    assert len(requests) == 2


def test_openrouter_decodes_tool_calls_and_sends_tool_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool = {
        "type": "function",
        "function": {"name": "read_file", "parameters": {"type": "object"}},
    }
    call = {
        "id": "test-call",
        "type": "function",
        "function": {"name": "read_file", "arguments": '{"path": "notes.txt"}'},
    }
    reasoning = [{"type": "reasoning.encrypted", "data": "opaque"}]
    sdk_client = Mock()
    sdk_client.chat.completions.create.side_effect = [
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=None,
                        tool_calls=[Mock(model_dump=Mock(return_value=call))],
                        reasoning_details=reasoning,
                    )
                ),
            ],
            usage=None,
        ),
        SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Готово"))], usage=None
        ),
    ]
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr("agent.llm.OpenAI", Mock(return_value=sdk_client))
    llm_client = OpenAICompatLLM(model_name="example/model")
    messages = [{"role": "user", "content": "Прочитай notes.txt"}]

    assert llm_client.complete(messages, tools=[tool]) == LLMResponse(
        text="", usage=None, tool_calls=[call], reasoning_details=reasoning
    )
    assert llm_client.complete(messages, tools=[tool], tool_choice="none").text == "Готово"
    first, second = sdk_client.chat.completions.create.call_args_list
    assert first.kwargs["tools"] == [tool]
    assert "tool_choice" not in first.kwargs
    assert second.kwargs["tool_choice"] == "none"
    assert second.kwargs["extra_body"] == {"provider": {"require_parameters": True}}


def test_openrouter_with_injected_sdk_does_not_retry_authentication_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    transport_package = DefaultHttpxClient.__bases__[0].__module__.split(".")[0]
    http = import_module(transport_package)
    requests: list[object] = []

    def reject_request(request: object):
        requests.append(request)
        return http.Response(401, json={"error": {"message": "Invalid test key"}})

    with DefaultHttpxClient(
        transport=http.MockTransport(reject_request), trust_env=False
    ) as http_client:
        sdk = OpenAI(
            base_url="https://openrouter.ai/api/v1", api_key="test", http_client=http_client
        )
        llm_client = OpenAICompatLLM(model_name="example/model", client=sdk)
        with pytest.raises(AuthenticationError, match="Invalid test key"):
            llm_client.complete([{"role": "user", "content": "Привет"}])

    assert len(requests) == 1


def _chunk(content: str | None = None, *, finish: str | None = None) -> SimpleNamespace:
    choice = SimpleNamespace(delta=SimpleNamespace(content=content), finish_reason=finish)
    return SimpleNamespace(choices=[choice], usage=None)


def _aicrew_sdk(monkeypatch, chunks) -> Mock:
    sdk = Mock()
    stream = MagicMock()
    stream.__enter__.return_value = stream
    stream.__iter__.return_value = iter(chunks)
    sdk.chat.completions.create.return_value = stream
    monkeypatch.setenv("AICREW_API_KEY", "test-only")
    monkeypatch.setattr("agent.llm.OpenAI", Mock(return_value=sdk))
    return sdk


def test_aicrew_collects_stream_text_and_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    usage_chunk = SimpleNamespace(
        choices=[], usage=SimpleNamespace(prompt_tokens=7, completion_tokens=3)
    )
    sdk = _aicrew_sdk(
        monkeypatch, [_chunk(), _chunk("Пере"), _chunk("нос"), _chunk(finish="stop"), usage_chunk]
    )
    messages = [{"role": "user", "content": "Привет"}]

    assert AICrewLLM("think").complete(messages) == LLMResponse("Перенос", Usage(7, 3))
    sdk.chat.completions.create.assert_called_once_with(
        model="think", messages=messages, temperature=0.0, stream=True
    )
    sdk.chat.completions.create.return_value.__exit__.assert_called_once()


@pytest.mark.parametrize("raise_during_stream", [True, False])
def test_aicrew_interrupted_stream_is_not_cached(tmp_path, monkeypatch, raise_during_stream):
    def chunks():
        yield _chunk("Неполный ответ")
        if raise_during_stream:
            raise ConnectionError("broken stream")

    sdk = _aicrew_sdk(monkeypatch, chunks())
    cached = CachedLLM(AICrewLLM("think"), model="think", cache_dir=tmp_path)
    error = ConnectionError if raise_during_stream else IncompleteStreamError

    with pytest.raises(error):
        cached.complete([{"role": "user", "content": "Привет"}])
    assert not list(tmp_path.iterdir())
    sdk.chat.completions.create.return_value.__exit__.assert_called_once()


def _tool_chunk(index, call_id, name, args):
    chunk = _chunk()
    chunk.choices[0].delta.tool_calls = [
        SimpleNamespace(
            index=index, id=call_id, function=SimpleNamespace(name=name, arguments=args)
        )
    ]
    return chunk


def test_aicrew_interleaved_calls_roundtrip(monkeypatch, tmp_path):
    from agent.config import build_agent, load_config

    (tmp_path / "a").write_text("one")
    (tmp_path / "b").write_text("two")
    sdk = _aicrew_sdk(
        monkeypatch,
        [
            _tool_chunk(0, "A", "read_", '{"path":"'),
            _tool_chunk(1, "B", "read_file", '{"path":"b'),
            _tool_chunk(1, None, None, '"}'),
            _tool_chunk(0, None, "file", 'a"}'),
            _chunk(finish="tool_calls"),
        ],
    )
    create = sdk.chat.completions.create
    final = MagicMock()
    final.__iter__.return_value = iter([_chunk("Готово", finish="stop")])
    create.side_effect = [create.return_value, final]
    config = load_config("review")
    config.tools = ["read_file"]
    config.max_tool_calls = 2
    agent = build_agent(config, AICrewLLM("test"), workspace=tmp_path)
    reply = agent.send("Сравни файлы")
    assert reply.endswith("Готово")
    assert "Чтение — успешно 2, ошибок 0" in reply
    first, second = [call.kwargs for call in create.call_args_list]
    assert first["tools"][0]["function"]["name"] == "read_file"
    assert "extra_body" not in first and "tool_choice" not in first
    assert second["tool_choice"] == "none"
    assert second["messages"][-2:] == [
        {"role": "tool", "tool_call_id": "A", "content": "one"},
        {"role": "tool", "tool_call_id": "B", "content": "two"},
    ]


@pytest.mark.parametrize("reason", [None, "length", "content_filter"])
def test_aicrew_never_returns_truncated_tool_calls(monkeypatch, reason):
    _aicrew_sdk(monkeypatch, [_tool_chunk(0, "A", "run_python", "{}"), _chunk(finish=reason)])
    with pytest.raises(IncompleteStreamError):
        AICrewLLM("test").complete([], tools=[{}])


def test_compatible_endpoint_reads_dotenv_and_respects_exported_settings(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_TIMEOUT", "12")
    monkeypatch.setenv("OPENROUTER_API_KEY", "other-service-key")
    (tmp_path / ".env").write_text(
        "OPENAI_BASE_URL=https://example.com/v1\nOPENAI_TIMEOUT=240\n", encoding="utf-8"
    )
    sdk = Mock()
    sdk.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="{}"))], usage=None
    )
    factory = Mock(return_value=sdk)
    monkeypatch.setattr("agent.llm.OpenAI", factory)

    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        OpenAICompatLLM("example-model")
    factory.assert_not_called()

    with (tmp_path / ".env").open("a", encoding="utf-8") as env:
        env.write("OPENAI_API_KEY=custom-key\n")
    llm_client = OpenAICompatLLM("example-model")
    llm_client.complete([{"role": "user", "content": "Ответь"}], json_schema={"type": "object"})

    factory.assert_called_once_with(
        base_url="https://example.com/v1", api_key="custom-key", max_retries=1, timeout=12.0
    )
    request = sdk.chat.completions.create.call_args.kwargs
    assert request["response_format"]["type"] == "json_schema"
    assert "extra_body" not in request


def test_openrouter_can_disable_reasoning_without_dropping_schema(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    sdk = Mock()
    sdk.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="{}"))], usage=None
    )
    monkeypatch.setattr("agent.llm.OpenAI", Mock(return_value=sdk))
    llm_client = OpenAICompatLLM("model", disable_reasoning=True)
    llm_client.complete([{"role": "user", "content": "Ответь"}], json_schema={"type": "object"})
    assert sdk.chat.completions.create.call_args.kwargs["extra_body"] == {
        "provider": {"require_parameters": True},
        "reasoning": {"enabled": False},
    }


@pytest.mark.parametrize("failure", ["timeout", "capacity", "quota"])
def test_aicrew_blocks_retry_fallback_and_generation(failure):
    from openai import APITimeoutError, RateLimitError

    from agent.config import build_agent
    from agent.types import ProviderCapacityError

    http = import_module(DefaultHttpxClient.__bases__[0].__module__.split(".")[0])
    calls = []

    def respond(request):
        calls.append(request)
        if failure == "timeout":
            raise http.ReadTimeout("delayed", request=request)
        message = "requests running or waiting" if failure == "capacity" else "quota"
        return http.Response(429, json={"error": {"message": message}})

    with DefaultHttpxClient(transport=http.MockTransport(respond), trust_env=False) as http_client:
        analyst = AICrewLLM("fake", client=OpenAI(api_key="mock", http_client=http_client))
        writer = FakeLLM([])
        agent = build_agent("clarification", writer, skill_llm_client=analyst)
        error = {
            "timeout": APITimeoutError,
            "capacity": ProviderCapacityError,
            "quota": RateLimitError,
        }[failure]
        with pytest.raises(error):
            agent.send("task")
    assert len(calls) == 1 and not writer.calls


@pytest.mark.parametrize("reason", ["stop", "length"])
def test_empty_or_partial_stream_not_cached(tmp_path, monkeypatch, reason):
    _aicrew_sdk(monkeypatch, [_chunk(" " if reason == "stop" else "partial", finish=reason)])
    with pytest.raises(IncompleteStreamError):
        CachedLLM(AICrewLLM("test"), "test", tmp_path).complete([])
    assert not list(tmp_path.iterdir())
