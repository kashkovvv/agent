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
