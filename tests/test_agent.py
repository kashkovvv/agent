from agent.agent import Agent
from agent.llm import FakeLLM
from agent.types import LLMResponse, Message, Usage


def test_agent_keeps_history_across_turns() -> None:
    fake_llm_client = FakeLLM(
        [
            LLMResponse(text="Первый ответ", usage=Usage(10, 4)),
            LLMResponse(text="Второй ответ", usage=Usage(15, 5)),
        ]
    )
    agent = Agent(llm_client=fake_llm_client, system_prompt="Отвечай кратко.")

    assert agent.send("Первый запрос") == "Первый ответ"
    assert agent.send("Сделай наоборот") == "Второй ответ"

    system: Message = {"role": "system", "content": "Отвечай кратко."}
    expected_history: list[Message] = [
        {"role": "user", "content": "Первый запрос"},
        {"role": "assistant", "content": "Первый ответ"},
        {"role": "user", "content": "Сделай наоборот"},
        {"role": "assistant", "content": "Второй ответ"},
    ]

    assert agent.history == expected_history
    assert fake_llm_client.calls[0].messages == [system, expected_history[0]]
    assert fake_llm_client.calls[1].messages == [system, *expected_history[:3]]
    assert [event.usage for event in agent.trace] == [Usage(10, 4), Usage(15, 5)]
