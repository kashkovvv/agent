import json

from agent.llm import FakeLLM
from agent.types import Continue, Skill, Turn


def test_base_skill_passes_the_turn_through() -> None:
    fake_llm_client = FakeLLM([])
    turn = Turn(
        history=[{"role": "user", "content": "Привет"}],
        user_text="Привет",
        llm_client=fake_llm_client,
        notes=[],
        state={},
        trace=[],
    )
    skill = Skill(max_questions=3)

    assert turn.llm_client is fake_llm_client
    assert isinstance(skill.before(turn), Continue)
    assert skill.after(turn, "Готово") == "Готово"
    assert skill.options == {"max_questions": 3}
    assert fake_llm_client.calls == []


def test_testing_skill_reports_real_python_output(tmp_path):
    from agent.config import build_agent, load_config
    from agent.types import LLMResponse

    config = load_config("testing")
    config.tools = ["run_python"]
    call = {
        "id": "test",
        "type": "function",
        "function": {"name": "run_python", "arguments": '{"code":"assert 1 + 1 == 2; print(42)"}'},
    }
    fake = FakeLLM([LLMResponse("", tool_calls=[call]), "Проверка пройдена"])
    agent = build_agent(config, fake, workspace=tmp_path)
    reply = agent.send("Проверь сложение")
    assert reply.endswith("Проверка пройдена")
    assert "Python — успешно 1, ошибок 0" in reply
    assert "run_python" in fake.calls[0].messages[0]["content"]
    assert json.loads(fake.calls[1].messages[-1]["content"])["stdout"] == "42\n"
    assert [event.kind for event in agent.trace] == [
        "skill",
        "llm_client",
        "tool",
        "llm_client",
        "skill",
    ]


def test_quality_skills_do_not_grant_tools_or_call_an_extra_model():
    from agent.config import build_agent

    for mode, instruction in [
        ("testing", "тесты не запускались"),
        ("review", "регрессионный тест"),
    ]:
        fake = FakeLLM(["Ответ"])
        agent = build_agent(mode, fake)
        assert agent.send("Проверь код").endswith("Ответ")
        assert len(fake.calls) == 1
        assert fake.calls[0].tools is None
        assert instruction in fake.calls[0].messages[0]["content"]
