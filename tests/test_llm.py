import pytest

from agent.llm import FakeLLM
from agent.types import LLMClient, LLMResponse, Message, Usage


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
