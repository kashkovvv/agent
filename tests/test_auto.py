"""Regression matrix for the shared automatic mode."""

import asyncio
import json
import shutil
import threading
from pathlib import Path

import httpx
import pytest

from agent.catalog import CATALOG, Capability, register_skill
from agent.config import build_agent, load_config
from agent.llm import FakeLLM
from agent.programs import run_program
from agent.progress import observer
from agent.tools import TOOL_REGISTRY, Tool, register_tool
from agent.types import LLMResponse
from agent.web import server
from agent.workspaces import access, default_root, project, save_root


def call(name, **args):
    return LLMResponse(
        "",
        tool_calls=[
            {
                "id": "id-" + name,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        ],
    )


def auto(path, answers, mode="none", analysis=None):
    config = load_config("auto")
    config.tools = access(mode)
    return build_agent(config, FakeLLM(answers), skill_llm_client=analysis, workspace=path)


def test_direct_and_false_claim(tmp_path):
    a = auto(tmp_path, ["Привет", "FFT", "All tests passed"])
    assert a.send("Привет") == "Привет"
    assert a.send("Что такое FFT?") == "FFT"
    assert all(e.kind == "llm_client" for e in a.trace)
    assert "All tests passed" not in a.send("Статус?")
    assert a.outcome == "partial"


def test_public_extensions(tmp_path):
    schema = {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
        "additionalProperties": False,
    }
    register_tool(
        Tool(
            "letters",
            "Count letters",
            schema,
            lambda workspace, text: {"count": len(text)},
            result_fields={"count": int},
        )
    )
    register_skill(
        "notes",
        Capability(
            "Заметки",
            "Group notes",
            lambda ctx: {"outcome": "groups", "items": [ctx.goal]},
            requires=("letters",),
        ),
    )
    try:
        replies = [
            call("skill_notes", goal="topic"),
            call("letters", text="abc"),
            call("write_file", path="notes.md", content="# Test"),
            "OK",
        ]
        a = auto(tmp_path, replies, "write")
        assert "notes.md" in a.send("Заметки")
        with pytest.raises(TypeError, match="count"):
            TOOL_REGISTRY["letters"].validate_result({"count": True})
        event = next(e for e in a.trace if e.name == "letters")
        assert event.data["encode_us"] >= 0 and event.data["result_chars"] > 0
        assert (tmp_path / "notes.md").read_text() == "# Test"
        assert [e.name for e in a.trace if e.kind == "skill"] == ["notes"]
    finally:
        CATALOG.pop("notes")
        TOOL_REGISTRY.pop("letters")


def test_readonly_and_confirmation(tmp_path):
    for mode in ("read", "write"):
        a = auto(tmp_path, [call("write_file", path="file.md", content="denied"), "Stopped"], mode)
        a.ask = True
        a.send("Save")
        assert not list(tmp_path.iterdir()) and a.outcome == "partial"
    a = auto(tmp_path, [call("write_file", path="file.md", content="denied"), "Stopped"], "execute")
    a.send("Только чтение")
    assert not list(tmp_path.iterdir())


def test_workspace_config(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    save_root(tmp_path / "one")
    first = project(default_root(), "demo", create=True)
    save_root(tmp_path / "two")
    second = project(default_root(), "demo", create=True)
    assert first != second and first.exists()
    (second.parent / "link").symlink_to(first)
    for name in ("..", "/tmp", "link", "../one/demo"):
        with pytest.raises(ValueError):
            project(default_root(), name, create=False)


def test_web_approval_rejected_and_model_binding(monkeypatch, tmp_path):
    models = []
    fake = FakeLLM([call("write_file", path="a.md", content="test"), "Остановлено"])

    def factory(model, **kwargs):
        models.append(model)
        return fake

    monkeypatch.setattr(server, "AICrewLLM", factory)

    async def verify():
        transport = httpx.ASGITransport(app=server.create_app(runtime_root=tmp_path))
        async with httpx.AsyncClient(
            transport=transport, base_url="http://localhost", headers={"x-harness": "1"}
        ) as c:
            settings = {
                "automatic": True,
                "mode": "write",
                "skills": [],
                "model": "nemo-fast",
                "analysis": "nemo-think",
                "project": "sample",
            }
            for invalid in ("../escape", "/tmp"):
                assert (
                    await c.post("/api/sessions", json={**settings, "project": invalid})
                ).status_code == 400
            sid = (await c.post("/api/sessions", json=settings)).json()["id"]
            path = "/api/sessions/" + sid
            await c.post(path + "/send", json={"text": "Сохрани файл"})
            for _ in range(50):
                run = (await c.get("/api/sessions")).json()[0]["runs"][0]
                if run["approval"]:
                    break
                await asyncio.sleep(0.01)
            assert run["approval"]["target"] == "a.md"
            assert (
                await c.post(path + "/approve", json={"id": "stale", "allow": True})
            ).status_code == 409
            assert (
                await c.post(path + "/approve", json={"id": run["approval"]["id"], "allow": False})
            ).status_code == 200
            assert "partial" in (await c.get(path + "/stream")).text
            assert not list((tmp_path / "sample").iterdir()) and models == [
                "nemo-fast",
                "nemo-think",
            ]

    asyncio.run(verify())


@pytest.mark.parametrize(
    ("file", "src"),
    [
        ("p.cpp", "#include <cassert>\nint main(){assert(6*7==42);}"),
        ("p.c", "int main(){return 0;}"),
        ("p.js", "require('assert').equal(6*7,42)"),
        ("p.ts", "const n:number=42; if(n!==42) throw Error()"),
        ("P.java", "class P {public static void main(String[] args){System.out.println(42);}}"),
        ("p.py", "assert 6*7==42"),
    ],
)
def test_adapters(tmp_path, isolated, file, src):
    if file.endswith(".ts") and not Path("web/node_modules/typescript/lib").exists():
        pytest.skip("npm ci required")
    if not shutil.which(
        {".java": "java", ".cpp": "g++", ".c": "gcc", ".py": "python3"}.get(
            Path(file).suffix, "node"
        )
    ):
        pytest.skip("missing toolchain")
    (tmp_path / file).write_text(src)
    result = run_program(tmp_path, path=file)
    assert result["exit_code"] == 0 and result["duration_ms"] and result["execution_id"], result


def test_sandbox_and_cancellation(tmp_path, isolated, monkeypatch):
    sentinel = tmp_path / "sentinel"
    sentinel.write_text("test")
    root = tmp_path / "project"
    root.mkdir()
    (root / "link").symlink_to(sentinel)
    monkeypatch.setenv("AICREW_API_KEY", "fake_canary")
    program = root / "p.py"
    program.write_text("""import socket,os,pathlib
assert not pathlib.Path('../sentinel').exists()
assert not pathlib.Path('link').exists()
assert not os.getenv('AICREW_API_KEY')
assert set(os.listdir('/sys/class/net') if os.path.isdir('/sys/class/net') else []) <= {'lo'}
assert set(i[1] for i in socket.if_nameindex()) <= {'lo'}
""")
    assert run_program(root, path="p.py")["exit_code"] == 0
    program.write_text("import time;time.sleep(10)")
    run = server.Run("stop")
    token = observer.set(run)
    timer = threading.Timer(0.25, lambda: setattr(run, "cancelled", True))
    try:
        timer.start()
        result = run_program(root, path="p.py")
        assert result["cancelled"] and result["duration_ms"] < 3000
    finally:
        timer.cancel()
        observer.reset(token)


def test_review_fix_and_recheck(tmp_path, isolated):
    src = tmp_path / "calc.py"
    src.write_text("def add(a,b):return a-b")
    test = tmp_path / "test_calc.py"
    test.write_text("from calc import add\ndef test_sum():assert add(2,3)==5")
    reviewer = FakeLLM(["high: subtract instead of add", "correct addition"])
    writer = FakeLLM(
        [
            call("read_file", path="calc.py"),
            call("run_tests"),
            call("fix_source", path="calc.py", content="def add(a,b):return a+b"),
            call("run_tests"),
            call("skill_review", goal="check latest"),
            "OK",
        ]
    )
    config = load_config("auto")
    config.tools = access("execute")
    a = build_agent(config, writer, skill_llm_client=reviewer, workspace=tmp_path)

    class Allow(server.Run):
        def approve(self, action, target):
            return action == "fix_source" and target == "calc.py"

    token = observer.set(Allow("run"))
    try:
        reply = a.send("Проведи ревью calc.py, проверь и исправь сложение")
    finally:
        observer.reset(token)
    assert "subtract" in writer.calls[1].messages[-1]["content"]
    assert "a+b" in reviewer.calls[-1].messages[-1]["content"]
    assert "test_failure" in reply and "passed" in reply and a.outcome == "done"
    assert "==5" in test.read_text() and "a+b" in src.read_text()


def test_compiler_diagnostic(tmp_path, isolated):
    if not shutil.which("g++"):
        pytest.skip("g++ unavailable")
    (tmp_path / "broken.cpp").write_text("int main( {")
    r = run_program(tmp_path, path="broken.cpp")
    assert r["diagnosis"] == "compile_error" and r["exit_code"] and "error" in r["stderr"]


def test_project_starters_and_malformed_call(tmp_path):
    malformed = call("write_file", path="../no", content="bad")
    malformed.tool_calls[0]["function"]["arguments"] = "invalid"
    a = auto(tmp_path, [malformed, "Could not write"], "write")
    a.send("Save")
    assert not list(tmp_path.iterdir()) and a.outcome == "partial"


def test_discussion_keeps_goal_and_waits_only_when_needed(tmp_path):
    question = {
        "key": "duration",
        "description": "Длительность",
        "question": "Сколько времени?",
        "status": "open",
        "impact": 3,
        "rework": 2,
        "answer_cost": 1,
        "security": False,
        "assumption": "60 минут",
    }
    info = {"intent": "task", "summary": "План", "stop_questions": False}
    model = FakeLLM(
        [
            json.dumps({**info, "details": [question]}),
            json.dumps({**info, "details": [], "stop_questions": True}),
        ]
    )
    writer = FakeLLM(["План на 30 минут"])
    a = build_agent("auto", writer, skill_llm_client=model, workspace=tmp_path)
    assert "Сколько времени" in a.send("Составь программу. Сначала уточни требования.")
    assert a.outcome == "waiting" and not writer.calls
    assert "30 минут" in a.send("30 минут, реши остальное сам")
    assert a.outcome == "done"
    assert "Составь программу" in str(writer.calls[-1].messages)


def test_stale_pass_after_write():
    from agent.results import outcome
    from agent.types import Event

    result = [
        Event("tool", "run_tests", data={"diagnosis": "passed", "exit_code": 0}),
        Event("tool", "write_file", data={"path": "x.py", "verified": True}),
    ]
    status, text = outcome(result, "All tests passed")
    assert status == "partial" and "All tests passed" not in text and "не проверены" in text


def test_inline_review_without_file_reads(tmp_path):
    reviewer = FakeLLM(["Пустой список вызывает ZeroDivisionError"])
    agent = auto(tmp_path, ["Используй проверку на пустой список"], analysis=reviewer)
    agent.send(
        "Проведи ревью функции mean. В проекте ничего не меняй.\n\n"
        "    def mean(values):\n        return sum(values) / len(values)"
    )
    assert len(reviewer.calls) == 1
    assert "def mean" in reviewer.calls[0].messages[-1]["content"]
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("answer", ["да", " Д ", "Y", "yes", "Нет", " н", "NO ", "N"])
def test_console_decision_retry(monkeypatch, answer):
    import sys

    from agent.cli import Console

    replies = iter(["", "может быть", answer])
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: next(replies))
    expected = "once" if answer.casefold().strip() in {"да", "д", "yes", "y"} else "deny"
    assert Console(False).approve("write_file", "x") == expected


def test_tui_confirmation_id(monkeypatch, capsys):
    from agent.cli import Console

    decisions = iter(["stale", "active"])

    def receive():
        frame = json.loads(capsys.readouterr().out)
        return json.dumps(
            {"id": frame["id"] if next(decisions) == "active" else "old", "answer": "Д"}
        )

    monkeypatch.setattr("builtins.input", receive)
    assert Console(True).approve("write_file", "a.md") == "once"
    assert not list(decisions)


def test_scoped_decisions_and_budget(tmp_path, monkeypatch):
    from agent import tools

    clock = [100.0]
    monkeypatch.setattr(tools, "perf_counter", lambda: clock[0])
    answers = iter(["deny", "session", "once"])
    requests = []

    class Listener:
        def stage(self, *args):
            pass

        def approve(self, action, target):
            clock[0] += 501
            requests.append((action, target))
            return next(answers)

    token = observer.set(Listener())
    try:
        replies = [
            call("write_file", path=name, content=name)
            for name in ("a.md", "b.md", "./a.md", "c.md")
        ]
        agent = auto(
            tmp_path,
            [
                *replies,
                "partial",
                call("write_file", path="d.md", content="d"),
                "done",
                call("write_file", path="a.md", content="a"),
                "done",
            ],
            "write",
        )
        agent.ask = True
        agent.send("документы")
        assert not (tmp_path / "a.md").exists()
        assert {p.name for p in tmp_path.iterdir()} == {"b.md", "c.md"}
        assert agent.outcome == "partial"
        assert agent.trace[1].data["wait_ms"] == 501000
        agent.send("ещё")
        assert len(requests) == 2 and (tmp_path / "d.md").exists()
        assert "write_file" in agent.send("/permissions")
        agent.send("/permissions ask")
        agent.send("снова")
        assert len(requests) == 3 and (tmp_path / "a.md").exists()
        assert len(agent.history) == 6
    finally:
        observer.reset(token)


def test_evidence_retry_and_final_state(tmp_path):
    a = auto(tmp_path, ["Вот код", "Готово"], "execute")
    result = a.send("Напиши многофайловый кликкер")
    assert a.outcome == "partial" and "Не подтверждено" in result
    assert len(a.trace) == 2
    b = auto(
        tmp_path, ["Вот код", call("write_file", path="a.md", content="ok"), "сохранено"], "write"
    )
    b.send("Создай Markdown-документ")
    assert b.outcome == "done" and (tmp_path / "a.md").exists()


def test_retry_provider_does_not_repeat_write(tmp_path, monkeypatch):
    from agent.types import ProviderCapacityError

    attempts = iter([call("write_file", path="a.md", content="ok"), None, LLMResponse("done")])

    def respond(messages):
        response = next(attempts)
        if response is None:
            raise ProviderCapacityError("busy")
        return response

    monkeypatch.setattr("agent.tools.sleep", lambda _: None)
    agent = auto(tmp_path, respond, "write")
    agent.send("Сохрани файл")
    assert agent.outcome == "done"
    assert [e.name for e in agent.trace if e.kind == "tool"] == ["write_file"]


def test_no_python_after_node(tmp_path, isolated):
    if not shutil.which("node"):
        pytest.skip("node unavailable")
    agent = auto(
        tmp_path,
        [
            call("write_file", path="a.test.js", content="require('node:test')('ok',()=>{})"),
            call("run_program", path="a.test.js"),
            "done",
        ],
        "execute",
    )
    agent.send("Напиши тесты на JS и запусти их")
    assert agent.outcome == "done"
    assert not (tmp_path / ".venv").exists()
    assert next(e for e in agent.trace if e.name == "run_program").data["tests"]["passed"] == 1


def test_failed_turn_preserves_only_effects(tmp_path):
    a = auto(tmp_path, [call("write_file", path="out.md", content="x")], "write")
    with pytest.raises(RuntimeError, match="FakeLLM"):
        a.send("Сохрани файл")
    assert not a.history and a.observations[-1]["path"] == "out.md"


def test_web_grant_change_keeps_history(tmp_path, monkeypatch):
    fake = FakeLLM(
        [
            call("write_file", path="a.md", content="a"),
            call("write_file", path="b.md", content="b"),
            "готово",
            "ответ",
        ]
    )
    monkeypatch.setattr(server, "AICrewLLM", lambda *a, **kw: fake)

    async def verify():
        transport = httpx.ASGITransport(app=server.create_app(runtime_root=tmp_path))
        async with httpx.AsyncClient(
            transport=transport, base_url="http://localhost", headers={"x-harness": "1"}
        ) as c:
            session = (
                await c.post(
                    "/api/sessions",
                    json={"automatic": True, "project": "sample", "mode": "execute"},
                )
            ).json()
            path = "/api/sessions/" + session["id"]
            await c.post(path + "/send", json={"text": "Запиши документы"})

            async def until(key):
                for _ in range(100):
                    run = (await c.get("/api/sessions")).json()[0]["runs"][-1]
                    if run[key]:
                        return run
                    await asyncio.sleep(0.01)
                raise AssertionError(run)

            run = await until("approval")
            change = {"mode": "read", "ask": True}
            assert (await c.post(path + "/permissions", json=change)).status_code == 409
            decision = {"id": run["approval"]["id"], "allow": True, "session": True}
            assert (await c.post(path + "/approve", json=decision)).status_code == 200
            assert (await c.post(path + "/approve", json=decision)).status_code == 409
            await until("reply")
            assert (tmp_path / "sample/b.md").read_text() == "b"
            assert not (await c.post(path + "/permissions", json=change)).json()["grants"]
            await c.post(path + "/send", json={"text": "продолжай"})
            await until("reply")
            assert "Запиши документы" in str(fake.calls[-1].messages)
            assert "write_file" not in str(fake.calls[-1].tools)

    asyncio.run(verify())


def test_legacy_web_symptoms_and_auto_retry(monkeypatch, tmp_path):
    draft = "Тесты не запускались.\n```python\nprint(42)\n```"
    main = FakeLLM([draft, draft])
    review = FakeLLM([""])
    monkeypatch.setattr(
        server, "AICrewLLM", lambda model, timeout: main if model == "writer" else review
    )
    settings = server.Settings(model="writer", skills=["testing", "review"], execute_tests=True)
    legacy = server.build(settings, tmp_path)
    reply = legacy.send("Напиши многофайловый кликкер")
    for fragment in (
        "Python не запускался",
        "Файлы не читались",
        "Запись через write_file не подтверждена",
        "Тесты не запускались",
        "Независимое ревью не завершено",
    ):
        assert fragment in reply
    assert not list(tmp_path.iterdir())
    assert not any(e.kind == "tool" for e in legacy.trace)
    assert "run_tests" in str(main.calls[0].tools)


def test_gui_exclusion_allows_explicit_tests(tmp_path):
    agent = auto(tmp_path, ["draft", "blocked"], "execute")
    result = agent.send("Проверь импорты без запуска интерфейса. Запусти pytest.")
    assert agent.outcome == "partial" and "Нет проверки" in result
    assert "run_tests" in str(agent._llm_client._llm_client.calls[-1].tools)


def test_cancelled_approval_never_success(tmp_path):
    class Cancel:
        def stage(self, *args):
            pass

        def approve(self, *args):
            raise server.Cancelled

    agent = auto(tmp_path, [call("write_file", path="stop.md", content="stop")], "execute")
    agent.ask = True
    token = observer.set(Cancel())
    try:
        with pytest.raises(server.Cancelled):
            agent.send("Сохрани файл")
        assert agent.trace[-1].status == "error" and agent.trace[-1].data["cancelled"]
        assert not agent.history and not list(tmp_path.iterdir())
    finally:
        observer.reset(token)


def test_approval_pty(tmp_path):
    import os
    import pty
    import subprocess
    import sys

    if sys.platform != "linux":
        pytest.skip("Linux terminal")
    master, slave = pty.openpty()
    script = """from agent.cli import Console
import sys
for _ in range(9):print(Console(False).approve('write_file','note.md'),file=sys.stderr)
"""
    try:
        with subprocess.Popen(
            [sys.executable, "-c", script], stdin=slave, stdout=slave, stderr=subprocess.PIPE
        ) as proc:
            try:
                os.write(master, "\n???\nда\n Д \nYes\ny\nнет\n Н \nno\nN\nсессия\n".encode())
                _, result = proc.communicate(timeout=10)
                assert [
                    word for word in result.decode().split() if word in ("once", "deny", "session")
                ] == ["once"] * 4 + ["deny"] * 4 + ["session"]
            finally:
                if proc.poll() is None:
                    proc.kill()
    finally:
        os.close(master)
        os.close(slave)


def test_program_requires_real_entrypoint(tmp_path):
    agent = auto(
        tmp_path,
        [call("write_file", path="game.py", content="class Game: pass"), "Готово", "Готово"],
        "write",
    )
    assert "Нет точки входа" in agent.send("Напиши многофайловый кликкер")
    assert agent.outcome == "partial"


def test_failed_smoke_not_masked_by_passing_pytest():
    from agent.results import outcome
    from agent.types import Event

    failed = Event("tool", "run_program", status="error", data={"path": "main.py", "exit_code": 1})
    ok = Event("tool", "run_tests", data={"exit_code": 0, "diagnosis": "passed"})
    assert outcome([failed, ok], "")[0] == "partial"
    rerun = Event("tool", "run_program", data={"path": "main.py", "exit_code": 0})
    assert outcome([failed, ok, rerun], "")[0] == "done"


def test_auto_retries_stream_without_dispatching_twice(tmp_path):
    from agent.llm import IncompleteStreamError

    replies = iter([call("write_file", path="note.md", content="ok"), None, LLMResponse("done")])

    def respond(messages):
        result = next(replies)
        if result is None:
            raise IncompleteStreamError
        return result

    a = auto(tmp_path, respond, "write")
    a.send("Создай файл note.md")
    assert a.outcome == "done"
    assert [e.name for e in a.trace if e.kind == "tool"] == ["write_file"]


def test_testing_advises_before_first_pytest(tmp_path):
    replies = iter(
        [
            call("write_file", path="lib.py", content="def consume() -> bool: return False"),
            call(
                "write_file",
                path="test_lib.py",
                content="from lib import consume\ndef test_use(): consume()",
            ),
            LLMResponse("**Выполненные проверки:** пример"),
        ]
    )

    def respond(messages):
        result = next(replies)
        if result.text:
            assert "consume L2" in messages[-1]["content"]
        return result

    a = auto(tmp_path, respond, "write")
    reply = a.send("Напиши тесты для consume")
    assert "Предложенные проверки" in reply and "не подтверждён" in reply


def test_missing_node_reported(tmp_path, monkeypatch):
    (tmp_path / "main.js").write_text("console.log(42)")
    monkeypatch.setattr("agent.programs._sandbox", lambda root: [])
    monkeypatch.setattr("agent.programs.shutil.which", lambda *args, **kwargs: None)
    a = auto(tmp_path, [call("run_program", path="main.js"), "Node unavailable"], "execute")
    a.send("Запусти main.js")
    event = next(e for e in a.trace if e.name == "run_program")
    assert "Unavailable toolchain: node" in event.data["error"]
    assert a.outcome == "partial"


def test_package_relative_imports(tmp_path, isolated):
    package = tmp_path / "demo"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "helper.py").write_text("value = 42")
    (package / "main.py").write_text("from .helper import value\nprint(value)")
    run = run_program(tmp_path, path="demo/main.py")
    assert run["command"].endswith("-m demo.main")
    assert run["exit_code"] == 0 and run["stdout"].strip() == "42"


def test_timeout_after_verified_write_keeps_session(tmp_path):
    from openai import APITimeoutError

    replies = iter([call("write_file", path="note.md", content="ok"), None, LLMResponse("ok")])

    def respond(messages):
        result = next(replies)
        if result is None:
            raise APITimeoutError(request=httpx.Request("POST", "https://example.invalid"))
        return result

    a = auto(tmp_path, respond, "write")
    reply = a.send("Создай файл note.md")
    assert a.outcome == "partial" and "note.md" in reply and "Истекло" in reply
    assert a.send("Продолжим") == "ok"


def test_fixture_correction_preserves_assertions(tmp_path, isolated):
    from agent.fixtures import fixture_setup

    source = """from types import SimpleNamespace
def test_clock():
    clock = SimpleNamespace()
    assert clock.time + 1 == 2
"""
    fixed = source.replace("    assert", "    clock.time = 1\n    assert")
    name = "test_clock.py"
    stdout = "test_clock.py::test_clock FAILED [100%]"
    assert not fixture_setup(name, source, fixed.replace("== 2", "== 3"), stdout)
    assert not fixture_setup(name, source, fixed.replace("= 1\n", "= f()\n"), stdout)
    assert not fixture_setup(name, source, fixed, "test_clock.py::test_clock PASSED")
    approvals = []

    class Allow(server.Run):
        def approve(self, action, target):
            approvals.append((action, target))
            return True

    token = observer.set(Allow("run"))
    try:
        agent = auto(
            tmp_path,
            [
                call("write_file", path=name, content=source),
                call("run_tests"),
                call("fix_source", path=name, content=fixed),
                call("run_tests"),
                "done",
            ],
            "execute",
        )
        agent.send("Создай тест и исправь найденные проблемы")
        assert approvals == [("fix_source", name)]
        assert agent.outcome == "done"
        assert (tmp_path / name).read_text() == fixed
        (tmp_path / name).write_text(source)
        other = auto(
            tmp_path,
            [
                call("read_file", path=name),
                call("run_tests"),
                call("fix_source", path=name, content=fixed),
                "blocked",
                "blocked",
            ],
            "execute",
        )
        other.send("Исправь ошибку")
        assert other.outcome == "partial"
        assert (tmp_path / name).read_text() == source
        assert approvals == [("fix_source", name)]
    finally:
        observer.reset(token)


def test_skill_menu_changes_after_observation(tmp_path):
    (tmp_path / "calc.py").write_text("a=1")
    agent = auto(tmp_path, [call("read_file", path="calc.py"), "ready"], "read")
    agent.send("Напиши тесты для calc.py")
    calls = agent._llm_client._llm_client.calls
    assert "skill_testing" not in str(calls[0].tools)
    assert "skill_testing" in str(calls[1].tools)


def test_repeated_skill_returns_next_action_without_rerunning(tmp_path):
    a = auto(
        tmp_path,
        [
            call("skill_testing", goal="test"),
            call("write_file", path="test_ok.py", content="def test_ok(): assert True"),
            "ready",
        ],
        "write",
    )
    a.send("Напиши тесты в файл test_ok.py")
    assert a.outcome == "done"
    assert "write_file" in a._llm_client._llm_client.calls[1].messages[-1]["content"]
    assert [e.data["outcome"] for e in a.trace if e.kind == "skill"] == ["guidance", "skipped"]


def test_scoped_unchanged_run_does_not_disable_followup(tmp_path):
    a = auto(tmp_path, ["draft", "blocked"], "execute")
    a.send(
        "Создай test_clock.py. Сначала запусти этот тест без изменений, он должен упасть. Затем исправь данные."
    )
    first = a._llm_client._llm_client.calls[0]
    assert "write_file" in str(first.tools) and "run_tests" in str(first.tools)
    assert a.outcome == "partial"
    b = auto(tmp_path, ["review"], "execute")
    b.send("Посмотри проект без изменений")
    assert "write_file" not in str(b._llm_client._llm_client.calls[0].tools)
