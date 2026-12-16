"""Offline agent workflows. Only fixed, reviewed fixtures are executed."""

import json
from itertools import combinations

import pytest

from agent.config import build_agent, load_config
from agent.llm import FakeLLM
from agent.tools import run_python
from agent.types import LLMResponse

PYTEST = "import pytest; raise SystemExit(pytest.main(['-q','--tb=short']))"
DISCOUNT = """def calculate_discount(price, discount):
    return price - price * discount / 100
"""
REFERENCE = """def calculate_discount(price, discount):
    if any(type(x) not in (int,float) for x in (price,discount)):
        raise TypeError
    if price<0 or not 0<=discount<=100:
        raise ValueError
    return round(price * (100-discount)/100,2)
"""
SUITE = """import pytest
from discount import calculate_discount as f

@pytest.mark.parametrize('p,d,expected',[(0,20,0),(100,0,100),(100,100,0),(20,25,15),
                                          (99.99,33.33,66.66),(9.99,15,8.49)])
def test_price(p,d,expected):
    assert f(p,d)==expected

@pytest.mark.parametrize('p,d',[(-10,20),(10,-1),(10,101)])
def test_range(p,d):
    with pytest.raises(ValueError): f(p,d)

@pytest.mark.parametrize('p,d',[(True,20),(1,False),('10',20),(1,None)])
def test_type(p,d):
    with pytest.raises(TypeError): f(p,d)
"""


def request(name, **args):
    return LLMResponse(
        "",
        tool_calls=[
            {
                "id": name,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        ],
    )


def analysis(**kwargs):
    return json.dumps(
        {"summary": "Проверка", "intent": "task", "stop_questions": False, "details": [], **kwargs}
    )


def test_discount_contract_and_independent_check(tmp_path):
    (tmp_path / "discount.py").write_text(DISCOUNT)
    config = load_config("testing", extra_skills=["review", "clarification"])
    config.tools = ["list_directory", "read_file", "write_file", "run_python"]
    writer = FakeLLM(
        [
            request("list_directory", path="."),
            request("read_file", path="discount.py"),
            request("write_file", path="test_discount.py", content=SUITE),
            request("run_python", code=PYTEST),
            "См. результаты",
        ]
    )
    reviewer = FakeLLM(
        [analysis(allow_write_file=True, allow_run_python=True), "Проверено по контракту"]
    )
    agent = build_agent(config, writer, skill_llm_client=reviewer, workspace=tmp_path)
    reply = agent.send("Проверь discount.py, создай и запусти тесты, проверь их независимо.")
    assert "Тестов 13, прошло 6, падений 7, ошибок 0" in reply
    assert (tmp_path / "discount.py").read_text() == DISCOUNT
    assert len(writer.calls) == 5 and len(reviewer.calls) == 2
    assert "7 failed" in reviewer.calls[-1].messages[-1]["content"]
    assert reviewer.calls[-1].tools is None
    (tmp_path / "discount.py").write_text(REFERENCE)
    assert run_python(tmp_path, code=PYTEST)["tests"]["passed"] == 13
    # Mutation removing only rounding must be detected by the two fractional cases.
    (tmp_path / "discount.py").write_text(
        REFERENCE.replace("round(price * (100-discount)/100,2)", "price * (100-discount)/100")
    )
    assert run_python(tmp_path, code=PYTEST)["tests"]["failed"] == 2
    (tmp_path / "discount.py").write_text(REFERENCE)
    (tmp_path / "test_discount.py").write_text(SUITE.replace("66.66", "66.67"))
    assert run_python(tmp_path, code=PYTEST)["tests"]["failed"] == 1


def test_multifile_project(tmp_path):
    (tmp_path / "config.py").write_text("LIMIT=3")
    (tmp_path / "app.py").write_text("from config import LIMIT\ndef clip(n): return min(n,LIMIT)")
    config = load_config("testing")
    config.tools = ["list_directory", "read_file", "write_file", "run_python"]
    writer = FakeLLM(
        [
            request("list_directory", path="."),
            request("read_file", path="app.py"),
            request("read_file", path="config.py"),
            request(
                "write_file",
                path="test_app.py",
                content="from app import clip\ndef test_clip(): assert list(map(clip,[2,3,4]))==[2,3,3]",
            ),
            request("run_python", code=PYTEST),
            "Результат",
        ]
    )
    agent = build_agent(config, writer, workspace=tmp_path)
    assert "Тестов 1, прошло 1" in agent.send("Изучи проект, создай и запусти тесты")
    assert [e.status for e in agent.trace if e.kind == "tool"] == ["ok"] * 5


@pytest.mark.parametrize(
    "skills",
    [s for n in range(1, 4) for s in combinations(("clarification", "review", "testing"), n)],
)
def test_all_skill_subsets_without_tools(skills, tmp_path):
    config = load_config("bare", extra_skills=skills)
    analyst = FakeLLM([analysis()] if "clarification" in skills else [])
    writer = FakeLLM(["Отчёт"])
    agent = build_agent(config, writer, skill_llm_client=analyst, workspace=tmp_path)
    result = agent.send("Проверь фрагмент")
    assert writer.calls[0].tools is None and not list(tmp_path.iterdir())
    if "testing" in skills:
        assert "Python не запускался" in result
    if "review" in skills:
        assert "Файлы не читались" in result


def test_many_decisions_terminate_without_repeats():
    details = [
        {
            "key": str(i),
            "question": f"Условие {i}?",
            "description": "Деталь",
            "assumption": str(i),
            "status": "open",
            "security": False,
            "impact": 3,
            "answer_cost": 1,
            "rework": 2,
        }
        for i in range(10)
    ]
    analyst = FakeLLM([analysis(details=details)] * 3)
    writer = FakeLLM(["План"])
    agent = build_agent("clarification", writer, skill_llm_client=analyst)
    first = agent.send("Спроектируй систему обработки событий").splitlines()
    second = agent.send("Принимаю первые три решения").splitlines()
    assert len(first) == 3 and len(second) == 2
    assert len({q.split(". ", 1)[1] for q in first + second}) == 5
    assert agent.send("Готово").startswith("План")
    assert len(analyst.calls) == 3 and len(writer.calls) == 1


def test_review_failure_keeps_draft_and_reports_missing_phase():
    config = load_config("testing", extra_skills=["code_review", "review"])
    assert [s.name for s in config.skills] == ["testing", "review"]
    agent = build_agent(config, FakeLLM(["```py\nassert True\n```"]), skill_llm_client=FakeLLM([]))
    reply = agent.send("Проверь")
    assert "assert True" in reply and "ревью не завершено" in reply
    assert agent.trace[-1].status == "error"
