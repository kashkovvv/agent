import json

import pytest

from agent import tools
from agent.agent import Agent
from agent.llm import FakeLLM
from agent.tools import TOOL_LIMIT_REPLY, TOOL_REGISTRY
from agent.types import LLMResponse, Usage
from evals.cache import CachedLLM


def call(call_id: str, name: str, **arguments) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
    }


def test_single_tool_call_sends_result_and_keeps_public_history(tmp_path) -> None:
    (tmp_path / "hello.txt").write_text("Привет!", encoding="utf-8")
    read = call("call_1", "read_file", path="hello.txt")
    reasoning = [{"type": "reasoning.encrypted", "data": "opaque"}]
    llm = FakeLLM(
        [LLMResponse("", Usage(), tool_calls=[read], reasoning_details=reasoning), "Готово"]
    )
    agent = Agent(llm, "Промпт", [], tools=[TOOL_REGISTRY["read_file"]], workspace=tmp_path)

    assert agent.send("Прочитай") == "Готово"
    assert llm.calls[0].messages[-1]["role"] == "user"
    assert llm.calls[1].messages[-2:] == [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [read],
            "reasoning_details": reasoning,
        },
        {"role": "tool", "content": "Привет!", "tool_call_id": "call_1"},
    ]
    assert llm.calls[1].tools == llm.calls[0].tools
    assert [item["role"] for item in agent.history] == ["user", "assistant"]
    assert [(event.kind, event.name) for event in agent.trace] == [
        ("llm_client", "fake"),
        ("tool", "read_file"),
        ("llm_client", "fake"),
    ]


def test_agent_writes_runs_and_reads_in_the_workspace(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "secret")
    llm = FakeLLM(
        [
            LLMResponse(
                "",
                Usage(),
                tool_calls=[
                    call("1", "write_file", path="src/helper.py", content="answer = '42'\n"),
                ],
            ),
            LLMResponse(
                "",
                Usage(),
                tool_calls=[
                    call(
                        "2",
                        "run_python",
                        code="from src.helper import answer\n"
                        "from pathlib import Path\nfrom os import getenv\n"
                        "assert getenv('OPENROUTER_API_KEY') is None\n"
                        "Path('answer.txt').write_text(answer)\nprint(answer)",
                    ),
                ],
            ),
            LLMResponse("", Usage(), tool_calls=[call("3", "read_file", path="answer.txt")]),
            "Результат 42",
        ]
    )
    agent = Agent(llm, "Промпт", [], tools=list(TOOL_REGISTRY.values()), workspace=tmp_path)

    assert agent.send("Посчитай и сохрани") == "Результат 42"
    assert (tmp_path / "src" / "helper.py").is_file()
    result = json.loads(llm.calls[2].messages[-1]["content"])
    assert result["exit_code"] == 0 and result["stdout"] == "42\n" and not result["stderr"]
    assert llm.calls[3].messages[-1]["content"] == "42"


def test_tool_limit_counts_individual_calls_and_stops_execution(tmp_path) -> None:
    llm = FakeLLM(
        [
            LLMResponse(
                "",
                Usage(),
                tool_calls=[
                    call("1", "write_file", path="first.txt", content="1"),
                    call("2", "write_file", path="second.txt", content="2"),
                ],
            ),
            LLMResponse(
                "", Usage(), tool_calls=[call("3", "write_file", path="third.txt", content="3")]
            ),
        ]
    )
    agent = Agent(
        llm,
        "Промпт",
        [],
        tools=[TOOL_REGISTRY["write_file"]],
        workspace=tmp_path,
        max_tool_calls=1,
    )

    answer = agent.send("Создай файлы")
    assert answer.startswith(TOOL_LIMIT_REPLY)
    assert "write_file first.txt" in answer and "не выполнены" in answer
    assert sorted(path.name for path in tmp_path.iterdir()) == ["first.txt"]
    assert [request.tool_choice for request in llm.calls] == [None, "none"]
    assert llm.calls[1].tools == llm.calls[0].tools
    assert [m["tool_call_id"] for m in llm.calls[1].messages[-2:]] == ["1", "2"]
    assert llm.calls[1].messages[-1]["content"] == TOOL_LIMIT_REPLY
    assert agent.history[-1]["content"] == answer


@pytest.mark.parametrize(
    ("name", "arguments", "error"),
    [
        ("missing", "{}", "Unknown or disabled tool: missing"),
        ("write_file", "{}", "Unknown or disabled tool: write_file"),
        ("read_file", "[]", "Tool arguments must be a JSON object"),
        ("read_file", "{", "Expecting property name"),
        ("read_file", '{"path": "missing.txt"}', "missing.txt"),
    ],
)
def test_agent_forwards_tool_errors_to_model(tmp_path, name, arguments, error) -> None:
    request = call("broken", name)
    request["function"]["arguments"] = arguments
    llm = FakeLLM([LLMResponse("", Usage(), tool_calls=[request]), "Учту ошибку"])
    agent = Agent(llm, "Промпт", [], tools=[TOOL_REGISTRY["read_file"]], workspace=tmp_path)

    assert agent.send("Запрос") == "Учту ошибку"
    assert error in llm.calls[1].messages[-1]["content"]
    assert agent.trace[1].status == "error"
    assert error in agent.trace[1].data["error"]


def test_disabled_tools_receive_no_declarations_and_do_not_execute(tmp_path) -> None:
    llm = FakeLLM(
        [LLMResponse("Текст", Usage(), tool_calls=[call("1", "write_file", path="x", content="y")])]
    )
    agent = Agent(llm, "Промпт", [], workspace=tmp_path)

    assert agent.send("Запрос") == "Текст"
    assert llm.calls[0].tools is None
    assert not list(tmp_path.iterdir())
    assert all(event.kind != "tool" for event in agent.trace)


def test_file_tools_reject_parent_paths_absolute_paths_and_symlink_escapes(tmp_path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    (workspace / "link").symlink_to(outside)

    for path in ["../outside.txt", str(outside), "link"]:
        with pytest.raises(ValueError, match="workspace"):
            tools.read_file(workspace, path=path)
        with pytest.raises(ValueError, match="workspace"):
            tools.write_file(workspace, path=path, content="changed")
    assert outside.read_text(encoding="utf-8") == "outside"


def test_python_tool_reports_failure_and_timeout(tmp_path, monkeypatch) -> None:
    result = tools.run_python(tmp_path, code="raise ValueError('failed')")
    assert result["exit_code"] == 1 and "failed" in result["stderr"]
    assert result["outcome"] == "nonzero" and result["tests"] is None
    monkeypatch.setattr(tools, "PYTHON_TIMEOUT", 0.1)
    result = tools.run_python(tmp_path, code="import time; time.sleep(10)")
    assert result["outcome"] == "timeout"


def test_cache_preserves_tool_protocol_and_keys_requests_by_tool_options(tmp_path) -> None:
    messages = [{"role": "user", "content": "Прочитай файл"}]
    request = call("1", "read_file", path="a.txt")
    reasoning = [{"type": "reasoning.encrypted", "data": "opaque"}]
    fake = FakeLLM(
        [
            "Без инструментов",
            LLMResponse("", Usage(), tool_calls=[request], reasoning_details=reasoning),
            "Готово",
        ]
    )
    cache = CachedLLM(fake, "model", tmp_path)
    definitions = [TOOL_REGISTRY["read_file"].definition()]

    assert cache.complete(messages).text == "Без инструментов"
    assert cache.complete(messages, tools=definitions).tool_calls == [request]
    assert cache.complete(messages, tools=definitions, tool_choice="none").text == "Готово"
    cached = cache.complete(messages, tools=definitions)
    assert cached.tool_calls == [request]
    assert cached.reasoning_details == reasoning
    assert len(fake.calls) == 3


def test_cache_reads_entries_saved_before_tool_reasoning_support(tmp_path) -> None:
    client = FakeLLM(["saved"])
    cache = CachedLLM(client, "model", tmp_path)
    messages = [{"role": "user", "content": "Привет"}]
    cache.complete(messages)
    entry = next(tmp_path.glob("*.json"))
    data = json.loads(entry.read_text(encoding="utf-8"))
    del data["reasoning_details"]
    entry.write_text(json.dumps(data), encoding="utf-8")

    assert cache.complete(messages).text == "saved"
    assert len(client.calls) == 1


def test_directory_and_protected_text(tmp_path):
    with pytest.raises(IsADirectoryError, match="list_directory"):
        tools.read_file(tmp_path, path=".")
    for name, raw in [
        ("binary", b"\x00"),
        ("huge", b"x" * 65537),
        ("invalid", b"\xff"),
        (".env", b"key"),
    ]:
        (tmp_path / name).write_bytes(raw)
        with pytest.raises(ValueError):
            tools.read_file(tmp_path, path=name)
        with pytest.raises(ValueError):
            tools.write_file(tmp_path, path=name, content="x")
        assert (tmp_path / name).read_bytes() == raw
    assert tools.write_file(tmp_path, path="src/a", content="")["verified"]
    assert tools.read_file(tmp_path, path="src/a") == ""
    assert tools.write_file(tmp_path, path="src/a", content="Я")["replaced"]
    assert tools.list_directory(tmp_path, path="src")["entries"] == [{"name": "a", "kind": "file"}]


@pytest.mark.parametrize(
    "command",
    ["import unittest; unittest.main()", "import pytest; raise SystemExit(pytest.main(['-q']))"],
)
def test_failed_suite_is_a_successful_tool_call(tmp_path, command):
    source = """import unittest
class Example(unittest.TestCase):
    def test_good(self): self.assertTrue(True)
    def test_bad(self): self.assertEqual(0, 1)
    def test_error(self): raise ValueError()
"""
    (tmp_path / "test_example.py").write_text(source)
    if "unittest" in command:
        command = "from test_example import Example; " + command
    fake = FakeLLM([LLMResponse("", tool_calls=[call("t", "run_python", code=command)]), "report"])
    agent = Agent(fake, "", tools=[TOOL_REGISTRY["run_python"]], workspace=tmp_path)
    agent.send("test")
    event = agent.trace[1]
    assert event.status == "ok" and event.data["exit_code"] == 1
    counts = event.data["tests"]
    assert counts["total"] == 3 and counts["passed"] == 1
    assert counts["failed"] + counts["errors"] == 2


def test_output_limit_and_syntax_error(tmp_path):
    assert "SyntaxError" in tools.run_python(tmp_path, code="if")["stderr"]
    result = tools.run_python(tmp_path, code="print('a'*100000)")
    assert result["truncated"] and len(result["stdout"]) == 8192


def test_identical_failures_are_skipped_until_write(tmp_path):
    calls = [call(str(i), "read_file", path="file") for i in range(3)]
    calls.insert(2, call("w", "write_file", path="file", content="new"))
    fake = FakeLLM([LLMResponse("", tool_calls=calls), "ok"])
    Agent(fake, "", tools=list(TOOL_REGISTRY.values()), workspace=tmp_path).send("test")
    results = fake.calls[-1].messages[-4:]
    assert json.loads(results[1]["content"])["outcome"] == "skipped"
    assert results[-1]["content"] == "new"
