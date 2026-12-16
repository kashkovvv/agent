"""Explicitly invoked provider checks. Never collected by a plain pytest run."""

import os

import pytest

from agent.llm import AICrewLLM, OpenAICompatLLM
from agent.types import Continue, LLMClient, Reply, Turn
from skills.clarification.skill import ClarificationSkill


@pytest.fixture
def analyst() -> LLMClient:
    model = os.environ.get("CLARIFICATION_MODEL")
    if not model:
        pytest.skip("Set CLARIFICATION_MODEL to send live requests")
    providers = {"aicrew": AICrewLLM, "openrouter": OpenAICompatLLM}
    return providers[os.environ["CLARIFICATION_PROVIDER"]](model, timeout=60)


@pytest.mark.parametrize(
    "task",
    [
        "Напиши функцию сортировки вектора целых по возрастанию через std::sort на месте.",
        "Добавь GET /health в FastAPI, статус 200 и JSON с единственным полем ok=true.",
        "Сделай функцию, которая принимает список чисел и возвращает сумму. Остальное на твой выбор.",
    ],
)
def test_clear_or_delegated(analyst: LLMClient, task: str) -> None:
    turn = Turn([{"role": "user", "content": task}], task, analyst, [], {}, [])
    decision = ClarificationSkill().before(turn)
    assert isinstance(decision, Continue), decision


def test_followup(analyst: LLMClient) -> None:
    task = "Напиши функцию для сортировки записей."
    turn = Turn([{"role": "user", "content": task}], task, analyst, [], {}, [])
    skill = ClarificationSkill()
    decision = skill.before(turn)
    assert isinstance(decision, Reply) and decision.text.startswith("1."), decision
    turn.history.append({"role": "assistant", "content": decision.text})
    turn.user_text = (
        "Python, список словарей, по целочисленному полю score по убыванию. "
        "Верни новый список. Все ключи есть, остальное реши сам."
    )
    turn.history.append({"role": "user", "content": turn.user_text})
    decision = skill.before(turn)
    assert isinstance(decision, Continue), decision
    assert "score" in turn.notes[0]
