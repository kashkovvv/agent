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


def test_combined_skills_ask_first_and_generate_once():
    config = load_config("testing", extra_skills=["review", "clarification", "testing"])
    question = {
        "key": "input",
        "description": "Ввод",
        "question": "Что на входе?",
        "status": "open",
        "impact": 3,
        "rework": 2,
        "answer_cost": 1,
        "security": False,
        "assumption": "Числа",
    }
    analysis = {"intent": "task", "summary": "Ревью и тесты", "stop_questions": False}
    analyst = FakeLLM(
        [json.dumps(dict(analysis, details=[question])), json.dumps(dict(analysis, details=[]))]
    )
    writer = FakeLLM(["Ревью и тесты"])
    agent = build_agent(config, writer, skill_llm_client=analyst)
    assert agent.send("Проверь код") == "1. Что на входе?"
    assert not writer.calls
    assert json.loads(analyst.calls[0].messages[1]["content"])["skills"] == [
        "clarification",
        "testing",
        "review",
    ]
    reply = agent.send("Числа")
    assert len(writer.calls) == 1
    assert reply.count("Инструменты за ход") == 1
    assert "Файлы не читались" in reply and "Python не запускался" in reply
    prompt = writer.calls[0].messages[0]["content"]
    assert "статическое ревью" in prompt and "запускаемые тесты" in prompt
    assert [s.name for s in agent.skills] == ["clarification", "testing", "review"]


def test_extra_skills_keep_yaml_options(tmp_path):
    (tmp_path / "prompt.md").write_text("Код")
    path = tmp_path / "my.yaml"
    path.write_text(
        "name: demo\nsystem_prompt: prompt.md\nskills:\n"
        "  - name: testing\n    options: {framework: unittest}\n"
    )
    config = load_config(path, extra_skills=["review", "testing", "review"])
    assert [s.name for s in config.skills] == ["testing", "review"]
    assert config.skills[0].options == {"framework": "unittest"}


def test_joint_review_observes_verified_artifacts_but_cannot_execute(tmp_path):
    config = load_config("testing", extra_skills=["review", "clarification"])
    config.tools = ["read_file", "write_file", "run_python"]
    source = tmp_path / "source.py"
    source.write_text("answer=5")
    analyst = FakeLLM(
        [
            json.dumps(
                {
                    "intent": "task",
                    "summary": "Проверить",
                    "stop_questions": False,
                    "details": [],
                    "allow_run_python": True,
                    "allow_write_file": True,
                }
            ),
            "Ошибка теста, ожидалось 5",
        ]
    )
    writer = FakeLLM(
        [
            call("read_file", path="source.py"),
            call("write_file", path="source.py", content="wrong"),
            call(
                "write_file",
                path="test_source.py",
                content="from source import answer\nassert answer==4",
            ),
            call("run_python", code="import test_source"),
            "Черновик",
        ]
    )
    reply = build_agent(config, writer, skill_llm_client=analyst, workspace=tmp_path).send(
        "Создай и запусти тест"
    )
    assert source.read_text() == "answer=5"
    assert reply.count("Инструменты за ход") == 1
    assert "Код выхода 1" in reply and "Ошибка теста" in reply
    review = analyst.calls[-1]
    assert review.tools is None and review.json_schema is None
    data = review.messages[-1]["content"]
    assert "AssertionError" in data and "answer==4" in data and "answer=5" in data


@pytest.mark.parametrize("policy", ["/readonly", "analysis", "malformed"])
def test_joint_restrictions_fail_closed(tmp_path, policy):
    config = load_config("testing", extra_skills=["review", "clarification"])
    config.tools = ["write_file", "run_python"]
    result = {"intent": "task", "summary": "Проверить", "stop_questions": False, "details": []}
    if policy == "analysis":
        result.update(allow_write_file=False, allow_run_python=False)
    fake = FakeLLM(
        [json.dumps(result)] * (2 if policy == "malformed" else 1)
        + [call("write_file", path="x", content="bad")]
    )
    agent = build_agent(config, fake, workspace=tmp_path)
    if policy == "/readonly":
        agent.send(policy)
    agent.send("Только чтение")
    assert fake.calls[-1].tools is None and not list(tmp_path.iterdir())


def test_retry_can_replace_own_test_only(tmp_path):
    config = load_config("testing")
    config.tools = ["write_file"]
    writer = FakeLLM([call("write_file", path="t", content=v) for v in ("1", "2")] + ["ok"])
    agent = build_agent(config, writer, workspace=tmp_path)
    agent.send("Напиши тест")
    assert (tmp_path / "t").read_text() == "2"
