from agent.agent import Agent
from agent.llm import FakeLLM
from agent.types import Continue, LLMResponse, Message, Reply, Skill, Turn, Usage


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


def test_skill_can_reply_before_the_main_model_call() -> None:
    class AskLanguageSkill(Skill):
        name = "ask_language"

        def before(self, turn: Turn) -> Reply:
            assert turn.user_text == "Напиши функцию для сортировки записей"
            return Reply(text="На каком языке писать?", data={"reason": "language"})

    fake_llm_client = FakeLLM([])
    agent = Agent(
        llm_client=fake_llm_client,
        system_prompt="Помогай писать код.",
        skills=[Skill(), AskLanguageSkill()],
    )

    assert agent.send("Напиши функцию для сортировки записей") == "На каком языке писать?"
    assert agent.history == [
        {"role": "user", "content": "Напиши функцию для сортировки записей"},
        {"role": "assistant", "content": "На каком языке писать?"},
    ]
    assert fake_llm_client.calls == []
    assert [(event.kind, event.name, event.status) for event in agent.trace] == [
        ("skill", "base", "ok"),
        ("skill", "ask_language", "ok"),
    ]
    assert [event.data for event in agent.trace] == [
        {"hook": "before", "decision": "continue"},
        {"hook": "before", "decision": "reply", "reason": "language"},
    ]


def test_skill_state_persists_and_notes_are_rebuilt_each_turn() -> None:
    class RememberLanguageSkill(Skill):
        def before(self, turn: Turn) -> Continue:
            if "language" not in turn.state:
                turn.state["language"] = turn.user_text
                turn.notes.append("Язык подтверждён.")

            turn.notes.append(f"Пиши на {turn.state['language']}.")
            return Continue()

    class CodeOnlySkill(Skill):
        def before(self, turn: Turn) -> Continue:
            assert turn.state == {}
            assert turn.notes[-1] == "Пиши на Python."
            turn.notes.append("Верни только код.")
            return Continue()

    fake_llm_client = FakeLLM(
        [
            LLMResponse(text="Первый ответ", usage=Usage()),
            LLMResponse(text="Второй ответ", usage=Usage()),
        ]
    )
    agent = Agent(
        llm_client=fake_llm_client,
        system_prompt="Помогай писать код.",
        skills=[RememberLanguageSkill(), CodeOnlySkill()],
    )

    agent.send("Python")
    agent.send("Теперь добавь сортировку.")

    assert fake_llm_client.calls[0].messages[0]["content"] == (
        "Помогай писать код.\n\nЯзык подтверждён.\n\nПиши на Python.\n\nВерни только код."
    )
    assert fake_llm_client.calls[1].messages[0]["content"] == (
        "Помогай писать код.\n\nПиши на Python.\n\nВерни только код."
    )


def test_agent_applies_after_hooks_in_order() -> None:
    class HeadingSkill(Skill):
        def before(self, turn: Turn) -> Continue:
            turn.state["heading"] = "Решение"
            return Continue()

        def after(self, turn: Turn, reply: str) -> str:
            return f"{turn.state['heading']}\n{reply}"

    class AssumptionsSkill(Skill):
        def after(self, turn: Turn, reply: str) -> str:
            assert reply == "Решение\nГотовый код"
            return f"{reply}\n\nДопущения\nВ каждой записи есть поле score."

    fake_llm_client = FakeLLM([LLMResponse(text="Готовый код", usage=Usage())])
    agent = Agent(
        llm_client=fake_llm_client,
        system_prompt="Помогай писать код.",
        skills=[HeadingSkill(), AssumptionsSkill()],
    )

    expected = "Решение\nГотовый код\n\nДопущения\nВ каждой записи есть поле score."

    assert agent.send("Напиши сортировку.") == expected
    assert agent.history[-1] == {"role": "assistant", "content": expected}
    after_events = [event for event in agent.trace if event.data.get("hook") == "after"]
    assert [(event.kind, event.status, event.data["changed"]) for event in after_events] == [
        ("skill", "ok", True),
        ("skill", "ok", True),
    ]


def test_agent_continues_after_skill_errors() -> None:
    class BrokenSkill(Skill):
        name = "broken"

        def before(self, turn: Turn) -> Continue:
            turn.notes.append("Незавершённая заметка.")
            raise RuntimeError("before упал")

        def after(self, turn: Turn, reply: str) -> str:
            raise RuntimeError("after упал")

    class WorkingSkill(Skill):
        def before(self, turn: Turn) -> Continue:
            turn.notes.append("Верни готовый код.")
            return Continue()

        def after(self, turn: Turn, reply: str) -> str:
            return f"Решение\n{reply}"

    fake_llm_client = FakeLLM([LLMResponse(text="Готовый код", usage=Usage())])
    agent = Agent(
        llm_client=fake_llm_client,
        system_prompt="Помогай писать код.",
        skills=[BrokenSkill(), WorkingSkill()],
    )

    assert agent.send("Напиши сортировку.") == "Решение\nГотовый код"
    assert fake_llm_client.calls[0].messages[0]["content"] == (
        "Помогай писать код.\n\nВерни готовый код."
    )

    errors = [event for event in agent.trace if event.status == "error"]
    assert [(event.kind, event.name) for event in errors] == [
        ("skill", "broken"),
        ("skill", "broken"),
    ]
    assert [event.data for event in errors] == [
        {"hook": "before", "error": "before упал"},
        {"hook": "after", "error": "after упал"},
    ]
