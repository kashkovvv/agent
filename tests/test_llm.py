import pytest

from agent.llm import FakeLLM, TracedLLM
from agent.types import Event, LLMClient, LLMResponse, Message, Usage


def test_fake_llm_returns_responses_in_order() -> None:
    first = LLMResponse(text="Первый ответ", usage=Usage())
    second = LLMResponse(text="Второй ответ", usage=Usage())
    client: LLMClient = FakeLLM([first, second])
    messages: list[Message] = [{"role": "user", "content": "Привет"}]

    assert client.complete(messages) == first
    assert client.complete(messages) == second


def test_fake_llm_raises_when_responses_run_out() -> None:
    client = FakeLLM([LLMResponse(text="Ответ", usage=Usage())])

    client.complete([{"role": "user", "content": "Первый запрос"}])

    with pytest.raises(RuntimeError, match="ответы закончились"):
        client.complete([{"role": "user", "content": "Второй запрос"}])


def test_fake_llm_keeps_a_snapshot_of_the_request() -> None:
    client = FakeLLM([LLMResponse(text="{}", usage=Usage())])
    messages: list[Message] = [{"role": "user", "content": "Привет"}]
    schema = {"type": "object"}

    client.complete(messages, json_schema=schema, temperature=0.25)

    messages[0]["content"] = "Изменённый текст"
    schema["type"] = "string"

    assert len(client.calls) == 1
    request = client.calls[0]
    assert request.messages == [{"role": "user", "content": "Привет"}]
    assert request.json_schema == {"type": "object"}
    assert request.temperature == 0.25


def test_fake_llm_can_compute_responses_from_messages() -> None:
    def respond(messages: list[Message]) -> LLMResponse:
        text = messages[-1]["content"]
        return LLMResponse(text=text.upper(), usage=Usage())

    client = FakeLLM(respond)

    first = client.complete([{"role": "user", "content": "привет"}])
    second = client.complete([{"role": "user", "content": "пока"}])

    assert first.text == "ПРИВЕТ"
    assert second.text == "ПОКА"
    assert len(client.calls) == 2


def test_traced_llm_records_duration_and_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    timestamps = iter([1.0, 1.012])
    monkeypatch.setattr("agent.llm.perf_counter", lambda: next(timestamps))

    response = LLMResponse(text="Готово", usage=Usage(input_tokens=12, output_tokens=4))
    fake = FakeLLM([response])
    trace: list[Event] = []
    client = TracedLLM(fake, trace, model="test-model")
    messages: list[Message] = [{"role": "user", "content": "Привет"}]

    assert client.complete(messages) is response
    assert fake.calls[0].messages == messages
    assert trace == [Event(kind="llm", name="test-model", ms=12, usage=response.usage)]


def test_traced_llm_records_failed_call(monkeypatch: pytest.MonkeyPatch) -> None:
    timestamps = iter([1.0, 1.007])
    monkeypatch.setattr("agent.llm.perf_counter", lambda: next(timestamps))

    trace: list[Event] = []
    client = TracedLLM(FakeLLM([]), trace, model="test-model")

    with pytest.raises(RuntimeError, match="ответы закончились"):
        client.complete([{"role": "user", "content": "Привет"}])

    assert trace == [
        Event(
            kind="llm",
            name="test-model",
            data={"error": "FakeLLM: подготовленные ответы закончились"},
            ms=7,
        )
    ]
