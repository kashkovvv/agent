import json

import pytest

from agent.config import build_agent, load_config
from agent.llm import FakeLLM
from agent.types import LLMResponse


def call(name, **args):
    return LLMResponse(
        "",
        tool_calls=[
            {
                "id": "test-call",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        ],
    )


@pytest.mark.parametrize("tool", ["write_file", "run_python"])
def test_review_rejects_mutating_tools_even_in_custom_config(tool):
    config = load_config("review")
    config.name = "custom"
    config.tools = ["read_file", tool]
    with pytest.raises(ValueError, match=tool):
        build_agent(config, FakeLLM([]))


def test_review_model_cannot_write_and_report_resets(tmp_path):
    config = load_config("review")
    config.tools = ["read_file"]
    fake = FakeLLM(
        [
            call("write_file", path="source.py", content="changed"),
            call("read_file", path="missing.py"),
            "Ошибка",
            "Следующий ответ",
        ]
    )
    agent = build_agent(config, fake, workspace=tmp_path)
    first = agent.send("Проверь файл")
    assert not (tmp_path / "source.py").exists()
    assert "Чтение — успешно 0, ошибок 1" in first
    assert "Запись — успешно 0, ошибок 1" in first
    second = agent.send("Теперь проверь фрагмент")
    assert "Файлы не читались" in second and "ошибок" not in second


def test_execution_evidence_includes_failure_and_retry(tmp_path):
    config = load_config("testing")
    config.tools = ["run_python"]
    fake = FakeLLM(
        [
            call("run_python", code="assert False"),
            call("run_python", code="assert True"),
            "Результат",
            "Продолжение",
        ]
    )
    agent = build_agent(config, fake, workspace=tmp_path)
    assert "Python — успешно 1, ошибок 1" in agent.send("Тесты")
    assert "AssertionError" in fake.calls[1].messages[-1]["content"]
    assert "Python не запускался" in agent.send("Объясни")


@pytest.mark.parametrize(
    ("mode", "option", "value"),
    [("testing", "framework", "unittest"), ("review", "focus", "обработка исключений")],
)
def test_quality_options(mode, option, value):
    config = load_config(mode)
    config.skills[0].options = {option: value}
    fake = FakeLLM(["Ответ"])
    build_agent(config, fake).send("Код")
    assert value in fake.calls[0].messages[0]["content"]
    for options in ({option: " "}, {option: False}, {"typo": 1}):
        config.skills[0].options = options
        with pytest.raises(ValueError, match=mode):
            build_agent(config, FakeLLM([]))
