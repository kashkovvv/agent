import json
from importlib import import_module

import pytest
from openai import AuthenticationError, DefaultHttpxClient, InternalServerError, OpenAI

from agent import llm
from agent.llm import FakeLLM, OpenAICompatLLM, TracedLLM
from agent.types import Event, LLMResponse, Usage

# Match the HTTP transport used by the installed version of the SDK.
httpx = import_module(DefaultHttpxClient.__bases__[0].__module__.split(".")[0])

MESSAGES = [{"role": "user", "content": "Привет"}]


def test_fake_returns_prepared_responses_and_snapshots_requests() -> None:
    response = LLMResponse("second", Usage(1, 2))
    fake = FakeLLM(["first", response])
    messages = [MESSAGES[0].copy()]
    schema: dict = {"type": "object", "properties": {"x": {"type": "string"}}}

    assert fake.complete(messages, schema, 0.5) == LLMResponse("first")
    messages[0]["content"] = "changed"
    schema["properties"]["x"]["type"] = "number"
    assert fake.complete(messages) is response
    assert fake.calls[0].messages == MESSAGES
    recorded_schema = fake.calls[0].json_schema
    assert recorded_schema is not None
    assert recorded_schema["properties"]["x"]["type"] == "string"
    assert fake.calls[0].temperature == 0.5
    with pytest.raises(RuntimeError, match="FakeLLM: no response for request 3"):
        fake.complete(messages)
    assert len(fake.calls) == 3


def test_fake_can_compute_a_response() -> None:
    fake = FakeLLM(lambda messages: messages[-1]["content"].upper())
    assert fake.complete(MESSAGES).text == "ПРИВЕТ"


def test_traced_model_records_usage_duration_and_failed_calls(monkeypatch) -> None:
    timestamps = iter([1.0, 1.012, 2.0, 2.003])
    monkeypatch.setattr(llm, "perf_counter", lambda: next(timestamps))
    trace: list[Event] = []
    fake = FakeLLM([LLMResponse("ok", Usage(9, 2))])
    client = TracedLLM(fake, trace, model="test-model")

    assert client.complete(MESSAGES, json_schema={"type": "object"}, temperature=0.1).text == "ok"
    assert fake.calls[0].json_schema == {"type": "object"}
    assert fake.calls[0].temperature == 0.1
    with pytest.raises(RuntimeError, match="FakeLLM"):
        client.complete(MESSAGES)
    assert trace[0] == Event("llm", "test-model", ms=12, usage=Usage(9, 2))
    assert trace[1].ms == 3
    assert trace[1].usage is None
    assert trace[1].data["type"] == "RuntimeError"


def completion(message=None, *, include_usage=True):
    data = {
        "id": "test",
        "model": "provider/model",
        "created": 123,
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": message or {"role": "assistant", "content": '{"ok": true}'},
            }
        ],
    }
    if include_usage:
        data["usage"] = {"prompt_tokens": 25, "completion_tokens": 7, "total_tokens": 32}
    return httpx.Response(200, json=data)


@pytest.fixture(autouse=True)
def isolated_api_environment(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for name in ("OPENAI_BASE_URL", "OPENAI_API_KEY", "OPENROUTER_API_KEY", "OPENAI_TIMEOUT"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def api(monkeypatch):
    """Use the real SDK's serialization, response parsing, and retry policy."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    clients = []

    def create(*responses):
        requests = []
        results = iter(responses)

        def handle(request):
            requests.append(request)
            response = next(results)
            if isinstance(response, Exception):
                raise response
            return response

        def factory(**options):
            sdk = OpenAI(http_client=httpx.Client(transport=httpx.MockTransport(handle)), **options)
            clients.append(sdk)
            return sdk

        monkeypatch.setattr(llm, "OpenAI", factory)
        return OpenAICompatLLM("provider/model"), requests

    yield create
    for client in clients:
        client.close()


def test_openrouter_requests_text_and_structured_output(api) -> None:
    client, requests = api(completion(), completion())
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}

    assert client.complete(MESSAGES).usage == Usage(25, 7)
    assert json.loads(client.complete(MESSAGES, schema, 0.25).text) == {"ok": True}
    assert str(requests[0].url) == "https://openrouter.ai/api/v1/chat/completions"
    assert requests[0].headers["Authorization"] == "Bearer test-key"
    assert json.loads(requests[0].content) == {
        "model": "provider/model",
        "messages": MESSAGES,
        "temperature": 0.0,
    }
    structured = json.loads(requests[1].content)
    assert structured["temperature"] == 0.25
    assert structured["provider"] == {"require_parameters": True}
    assert structured["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "response", "schema": schema, "strict": True},
    }


def test_openrouter_preserves_tool_calls_and_optional_reasoning(api) -> None:
    call = {"id": "call_1", "type": "function", "function": {"name": "sample", "arguments": "{}"}}
    reasoning = [{"type": "reasoning.encrypted", "data": "opaque"}]
    tools = [{"type": "function", "function": {"name": "sample"}}]
    client, requests = api(
        completion(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [call],
                "reasoning_details": reasoning,
            },
            include_usage=False,
        ),
        completion(),
    )

    assert client.complete(MESSAGES, tools=tools) == LLMResponse("", Usage(), [call], reasoning)
    client.complete(MESSAGES, tools=tools, tool_choice="none")
    initial, final = [json.loads(request.content) for request in requests]
    assert initial["tools"] == final["tools"] == tools
    assert "tool_choice" not in initial
    assert final["tool_choice"] == "none"


def api_error(status: int):
    return httpx.Response(
        status, json={"error": {"message": "test error"}}, headers={"retry-after-ms": "1"}
    )


@pytest.mark.parametrize("failure", [api_error(503), api_error(429), httpx.ConnectError("offline")])
def test_openrouter_retries_temporary_error_once(api, failure) -> None:
    client, requests = api(failure, completion())
    assert client.complete(MESSAGES).usage == Usage(25, 7)
    assert len(requests) == 2
    assert requests[0].content == requests[1].content


def test_openrouter_propagates_second_failure(api) -> None:
    client, requests = api(api_error(503), api_error(503))
    with pytest.raises(InternalServerError, match="test error"):
        client.complete(MESSAGES)
    assert len(requests) == 2


def test_openrouter_does_not_retry_authentication_failure(api) -> None:
    client, requests = api(api_error(401))
    with pytest.raises(AuthenticationError, match="test error"):
        client.complete(MESSAGES)
    assert len(requests) == 1


def test_openrouter_requires_the_openrouter_key(monkeypatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated")
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        OpenAICompatLLM("provider/model")


def test_custom_api_endpoint_and_key(api, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://aicrew.fun/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "custom-key")
    client, requests = api(completion())
    client.model = "think"
    client.complete(MESSAGES, json_schema={"type": "object", "properties": {}})
    assert str(requests[0].url) == "https://aicrew.fun/v1/chat/completions"
    assert requests[0].headers["Authorization"] == "Bearer custom-key"
    body = json.loads(requests[0].content)
    assert body["model"] == "think"
    assert "response_format" in body
    assert "provider" not in body


def test_configured_request_timeout(api, monkeypatch):
    monkeypatch.setenv("OPENAI_TIMEOUT", "240")
    client, _ = api(completion())
    assert client.client.timeout == 240


def test_default_request_timeout(api, monkeypatch):
    monkeypatch.delenv("OPENAI_TIMEOUT", raising=False)
    client, _ = api(completion())
    assert client.client.timeout == 180


def test_api_settings_are_loaded_from_dotenv(api, tmp_path):
    (tmp_path / ".env").write_text(
        "OPENAI_BASE_URL=https://aicrew.fun/v1\nOPENAI_API_KEY=file-key\nOPENAI_TIMEOUT=240\n",
        encoding="utf-8",
    )
    client, requests = api(completion())
    client.complete(MESSAGES)
    assert str(requests[0].url) == "https://aicrew.fun/v1/chat/completions"
    assert requests[0].headers["Authorization"] == "Bearer file-key"
    assert client.client.timeout == 240


def test_exported_environment_has_priority_over_dotenv(api, tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("OPENAI_TIMEOUT=240\n", encoding="utf-8")
    monkeypatch.setenv("OPENAI_TIMEOUT", "300")
    client, _ = api(completion())
    assert client.client.timeout == 300
