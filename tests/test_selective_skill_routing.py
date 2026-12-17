import json
import pytest

from agent.agent import Agent
from agent.catalog import has_implementation, required_contract
from agent.config import build_agent, load_config
from agent.llm import FakeLLM
from agent.types import LLMResponse
from agent.workspaces import access


def make(root, main, analyst, mode="none", enabled=None):
    config = load_config("auto")
    config.tools = access(mode)
    config.available = enabled
    return build_agent(config, main, skill_llm_client=analyst, workspace=root)


def analysis(*details):
    return json.dumps({"intent": "task", "summary": "Условия определены",
                       "stop_questions": False, "details": list(details)})


def tool(name, **args):
    return LLMResponse("", tool_calls=[{"id": name, "type": "function",
                       "function": {"name": name, "arguments": json.dumps(args)}}])


@pytest.mark.parametrize(("prompt", "count"), [
    ("Напиши функцию, которая сортирует список.", 3),
    ("Напиши суффиксный автомат", 2),
    ("Напиши суффиксный автомат на C++", 1),
])
def test_required_contract_before_any_model(tmp_path, prompt, count):
    main, analyst = FakeLLM([]), FakeLLM([])
    agent = make(tmp_path, main, analyst)
    assert agent.send(prompt).count("?") == count
    assert agent.outcome == "waiting"
    assert not main.calls and not analyst.calls
    assert [e.name for e in agent.trace] == ["clarification"]


@pytest.mark.parametrize("prompt,enabled", [
    ("Привет!", None),
    ("Напиши на JavaScript функцию fib(n), итеративно возвращающую n-е число Фибоначчи, n от 0 до 90.", None),
    ("Напиши функцию сортировки.", ["review", "testing"]),
    ("Напиши скрипт. Без уточнений.", None),
])
def test_no_unneeded_or_disabled_clarification(tmp_path, prompt, enabled):
    main, analyst = FakeLLM(["готово"]), FakeLLM([])
    agent = make(tmp_path, main, analyst, enabled=enabled)
    assert agent.send(prompt) == "готово"
    assert not analyst.calls and not any(e.kind == "skill" for e in agent.trace)


def test_parenthesized_runtime_does_not_hide_implementation_intent(tmp_path):
    prompt = "На JavaScript (Node.js) напиши функцию, которая валидирует email."
    detail = {"key": "strictness", "description": "Правила email", "question": "Нужна строгая проверка?",
              "status": "open", "impact": 3, "rework": 1, "answer_cost": 1,
              "security": False, "assumption": "Простой формат"}
    main, analyst = FakeLLM([]), FakeLLM([analysis(detail)])
    agent = make(tmp_path, main, analyst)
    assert not required_contract(prompt)
    assert agent.send(prompt) == "1. Нужна строгая проверка?"
    assert not main.calls


def test_testing_after_source_on_continuation(tmp_path):
    main = FakeLLM([tool("write_file", path="sorting.py", content="def sort(xs): return sorted(xs)"),
                    tool("write_file", path="test_sorting.py",
                         content="from sorting import sort\ndef test_sort(): assert sort([2,1]) == [1,2]"),
                    "готово"])
    agent = make(tmp_path, main, FakeLLM([analysis()]), "write")
    assert "На каком языке" in agent.send("Напиши функцию, которая сортирует список.")
    start = len(agent.trace)
    agent.send("Python, целые числа, по возрастанию, вернуть новый список. Сохрани реализацию и добавь тесты.")
    trace = [(e.kind, e.name, e.data.get("path")) for e in agent.trace[start:]]
    assert trace.index(("tool", "write_file", "sorting.py")) < trace.index(("skill", "testing", None))
    assert trace.index(("skill", "testing", None)) < trace.index(("tool", "write_file", "test_sorting.py"))
    assert "skill_testing" not in str(main.calls[0].tools)
    assert not has_implementation({"tests/sorting.py": "...", "test_sorting.py": "..."})


def test_inline_test_guidance_without_file_access(tmp_path):
    agent = make(tmp_path, FakeLLM(["Код и тесты в ответе."]), FakeLLM([]))
    agent.send("Напиши на Python функцию is_palindrome(s: str) -> bool. Добавь тесты на pytest.")
    assert any(e.kind == "skill" and e.name == "testing" for e in agent.trace)
    assert not any(e.name == "missing_evidence" for e in agent.trace)
    assert not any(e.name == "run_tests" for e in agent.trace)
