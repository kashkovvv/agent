import json

import pytest

from agent.catalog import (
    has_implementation,
    implementation_requested,
    is_test_artifact,
    required_contract,
)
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


DEMO = (
    "Создай Python-модуль calc.py с функцией add(a,b) для целых чисел. "
    "Добавь отдельный файл test_calc.py с двумя проверками pytest для 2+3 и -1+1. "
    "Запусти pytest. Без уточнений."
)
SOURCE = "def add(a,b): return a+b"
TESTS = (
    "from calc import add\n"
    "def test_positive(): assert add(2, 3) == 5\n"
    "def test_signed(): assert add(-1, 1) == 0\n"
)


def batch(*replies):
    calls = [
        {**call, "id": f"{call['id']}-{idx}"}
        for idx, reply in enumerate(replies)
        for call in reply.tool_calls
    ]
    return LLMResponse("", tool_calls=calls)


def interactions(agent):
    return [
        (e.name, e.data.get("path"))
        for e in agent.trace if e.kind in ("skill", "tool")
    ]


def test_exact_demo_waits_for_confirmed_new_source_and_reissues_batched_tests(tmp_path, isolated):
    # Reading an unrelated source cannot satisfy this new implementation request.
    (tmp_path / "existing.py").write_text("def old(): pass")
    source = tool("write_file", path="calc.py", content=SOURCE)
    tests = tool("write_file", path="test_calc.py", content=TESTS)
    pytest_call = tool("run_tests")
    main = FakeLLM([
        tool("read_file", path="existing.py"),
        batch(source, tests, pytest_call),
        batch(tests, pytest_call),
        "готово",
    ])
    agent = make(tmp_path, main, FakeLLM([]), "execute")
    result = agent.send(DEMO)
    assert interactions(agent) == [
        ("read_file", "existing.py"),
        ("write_file", "calc.py"),
        ("testing", None),
        ("write_file", "test_calc.py"),
        ("run_tests", None),
    ]
    assert "skill_testing" not in str(main.calls[1].tools)
    assert any("Вызов не выполнен" in m["content"] for m in main.calls[2].messages
               if m["role"] == "tool")
    for idx, message in enumerate(main.calls[2].messages):
        if not message.get("tool_calls"):
            continue
        ids = [call["id"] for call in message["tool_calls"]]
        results = main.calls[2].messages[idx+1:idx+1+len(ids)]
        assert [m["tool_call_id"] for m in results] == ids
    event = next(e for e in agent.trace if e.name == "run_tests")
    assert event.data["exit_code"] == 0
    assert event.data["tests"]["passed"] == 2
    assert "прошло 2 из 2" in result


@pytest.mark.parametrize(("order", "first"), [
    ("Сначала исходник, потом тесты. Добавь тесты на pytest.", ("write_file", "calc.py")),
    ("Сначала напиши тесты на pytest, затем исходник.", ("testing", None)),
])
def test_distinguishes_source_first_from_explicit_tdd(tmp_path, order, first):
    main = FakeLLM([tool("write_file", path="calc.py", content=SOURCE), "готово"])
    agent = make(tmp_path, main, FakeLLM([]), "write")
    agent.send("Напиши на Python функцию add(a,b). Без уточнений. " + order)
    assert interactions(agent)[0] == first


def test_test_only_for_existing_source_remains_available(tmp_path):
    (tmp_path / "calc.py").write_text(SOURCE)
    prompt = "Напиши тесты для функции add в существующем calc.py. Сохрани тесты в test_calc.py."
    assert not implementation_requested(prompt)
    main = FakeLLM([tool("read_file", path="calc.py"),
                    tool("write_file", path="test_calc.py", content=TESTS), "готово"])
    agent = make(tmp_path, main, FakeLLM([]), "write")
    agent.send(prompt)
    assert interactions(agent) == [
        ("testing", None), ("read_file", "calc.py"), ("write_file", "test_calc.py")
    ]
    assert (tmp_path / "calc.py").read_text() == SOURCE


def test_file_name_dot_does_not_hide_implementation():
    assert implementation_requested("Создай calc.py с функцией add(a,b).")
    assert implementation_requested("Создай Python-модуль calc.py с функцией add(a,b).")
    assert not has_implementation({"calc.py": "", "test_calc.py": TESTS, "README.md": SOURCE})


def test_verb_testing_connection_does_not_dispatch_testing(tmp_path):
    agent = make(tmp_path, FakeLLM(["готово"]), FakeLLM([]))
    agent.send("Напиши на Python функцию, которая тестирует подключение. Без уточнений.")
    assert not interactions(agent)


def test_conventional_test_names_do_not_match_real_source_suffixes():
    assert has_implementation({"shortest.py": "def shortest(): pass"})
    assert is_test_artifact("tests.py")
    assert is_test_artifact("ShortestTest.java")
    assert not has_implementation({"tests.py": TESTS, "ShortestTest.java": "class ShortestTest {}"})
