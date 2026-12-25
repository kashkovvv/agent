"""Offline checks for the same HTTP and SSE protocol as the workspace."""

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from agent.agent import Agent
from agent.llm import FakeLLM
from agent.types import LLMResponse
from agent.web import server


def client(workspace: Path | None = None):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=server.create_app(workspace)),
        base_url="http://localhost",
        headers={"x-harness": "1"},
    )


async def finish(c, path):
    stream = await c.get(path + "/stream")
    assert stream.headers["content-type"].startswith("text/event-stream")
    updates = [
        json.loads(line[6:])["run"]
        for line in stream.text.splitlines()
        if line.startswith("data: ")
    ]
    assert updates[-1]["status"] != "running"
    return updates[-1]


def test_demo_questions_and_history(monkeypatch):
    monkeypatch.setattr("agent.web.demo.sleep", lambda _: None)

    async def run():
        async with client() as c:
            created = await c.post("/api/sessions", json={"provider": "demo"})
            path = "/api/sessions/" + created.json()["id"]
            await c.post(path + "/send", json={"text": "Экспорт"})
            first = await finish(c, path)
            assert first["questions"] == server.demo.QUESTIONS and first["status"] == "waiting"
            assert first["events"][-1]["data"]["decision"] == "reply"
            await c.post(path + "/send", json={"text": "CSV, список словарей"})
            result = await finish(c, path)
            assert result["status"] == "done" and "export_report" in result["reply"]
            history = (await c.get("/api/sessions")).json()
            assert len(history) == 1 and len(history[0]["runs"]) == 2
            assert (await c.delete(path)).status_code == 200
            assert (await c.get("/api/sessions")).json() == []

    asyncio.run(run())


@pytest.mark.parametrize("skill", ["review", "testing"])
def test_quality_hooks_no_invented_runs(monkeypatch, skill):
    monkeypatch.setattr("agent.web.demo.sleep", lambda _: None)

    async def run():
        async with client() as c:
            session = (
                await c.post("/api/sessions", json={"provider": "demo", "example": skill})
            ).json()
            path = "/api/sessions/" + session["id"]
            await c.post(path + "/send", json={"text": server.demo.PROMPTS[skill]})
            result = await finish(c, path)
            assert [e["kind"] for e in result["events"]] == ["skill", "llm_client", "skill"]
            assert result["events"][0]["name"] == skill
            if skill == "testing":
                assert "Python не запускался" in result["reply"]

    asyncio.run(run())


def test_stop_blocks_parallel_and_rolls_back(monkeypatch):
    import threading

    gate = threading.Event()
    fake = FakeLLM(lambda messages: "complete" if gate.wait(3) else "expired")
    monkeypatch.setattr(server, "build", lambda *_: Agent(fake, "system"))

    async def run():
        async with client() as c:
            session = (await c.post("/api/sessions", json={})).json()
            path = "/api/sessions/" + session["id"]
            msg = {"text": "отменить"}
            await c.post(path + "/send", json=msg)
            assert (await c.post(path + "/send", json=msg)).status_code == 409
            assert (await c.delete(path)).status_code == 409
            await c.post(path + "/stop")
            gate.set()
            assert (await finish(c, path))["status"] == "cancelled"
            await c.post(path + "/send", json={"text": "продолжить"})
            assert (await finish(c, path))["status"] == "done"
            assert [m["content"] for m in fake.calls[-1].messages] == ["system", "продолжить"]

    asyncio.run(run())


def test_read_only_and_error_privacy(tmp_path, monkeypatch):
    (tmp_path / "code.py").write_text("private_source")

    def respond(messages):
        if messages[-1]["content"] == "bad":
            raise RuntimeError("private_key")
        if messages[-1]["role"] == "tool":
            return "checked"
        return LLMResponse(
            "",
            tool_calls=[
                {
                    "type": "function",
                    "id": name,
                    "function": {"name": name, "arguments": json.dumps({"path": "code.py"})},
                }
                for name in ("write_file", "read_file")
            ],
        )

    fake = FakeLLM(respond)
    monkeypatch.setattr(server, "AICrewLLM", lambda *a, **kw: fake)
    monkeypatch.setenv("AICREW_API_KEY", "private_key")

    async def run():
        async with client(tmp_path) as c:
            assert "private_key" not in (await c.get("/api/info")).text
            config = {"skills": [], "files": True}
            sid = (await c.post("/api/sessions", json=config)).json()["id"]
            path = "/api/sessions/" + sid
            await c.post(path + "/send", json={"text": "bad"})
            error = await finish(c, path)
            assert error["status"] == "error" and "private_key" not in str(error)
            await c.post(path + "/send", json={"text": "ok"})
            result = await finish(c, path)
            assert result["reply"] == "checked"
            assert "private_source" not in str(result) and "bad" not in str(fake.calls[-1].messages)
            assert (tmp_path / "code.py").read_text() == "private_source"
            assert fake.calls[-1].messages[-1]["content"] == "private_source"
            assert result["events"][1]["status"] == "error"

    asyncio.run(run())


def test_http_guards():
    async def run():
        async with client() as c:
            assert (await c.post("/api/sessions", json={"files": True})).status_code == 400
            assert (await c.post("/api/sessions", json={"skills": ["unknown"]})).status_code == 422
            assert (
                await c.post("/api/sessions", json={}, headers={"origin": "http://other"})
            ).status_code == 403
            assert (
                await c.post("/api/sessions", json={}, headers={"x-harness": ""})
            ).status_code == 403
            assert (await c.get("/api/sessions/missing/stream")).status_code == 404

    asyncio.run(run())


@pytest.mark.parametrize("mask", range(8))
def test_shared_permissions(mask, tmp_path, monkeypatch):
    monkeypatch.setattr(server, "AICrewLLM", lambda *a, **kw: FakeLLM([]))
    settings = server.Settings(
        skills=["testing"],
        files=bool(mask & 1),
        write_files=bool(mask & 2),
        execute_tests=bool(mask & 4),
    )
    runner = server.build(settings, tmp_path)._tool_runner
    expected = set()
    if mask & 1:
        expected.update(["list_directory", "read_file"])
    if mask & 2:
        expected.add("write_file")
    if mask & 4:
        expected.add("run_tests")
    if mask == 7:
        expected.add("fix_source")
    assert (set(runner.tools) if runner else set()) == expected
    if runner:
        assert runner.workspace == tmp_path


def test_shared_web_project(tmp_path, monkeypatch):
    fake = FakeLLM(
        [
            LLMResponse(
                "",
                tool_calls=[
                    {
                        "type": "function",
                        "id": "create",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps({"path": "example.py", "content": "x = 1"}),
                        },
                    }
                ],
            ),
            "done",
            "Тесты не запрашивались.",  # Ответ на напоминание после записи.
        ]
    )
    monkeypatch.setattr(server, "AICrewLLM", lambda *a, **kw: fake)

    async def run():
        async with client(tmp_path) as c:
            url = "/api/sessions"
            for body in [
                {"skills": ["review"], "write_files": True},
                {"provider": "demo", "write_files": True},
                {"execute_tests": True},
            ]:
                assert (await c.post(url, json=body)).status_code == 400
            body = {
                "skills": ["testing"],
                "files": True,
                "write_files": True,
                "execute_tests": True,
            }
            first = (await c.post(url, json=body)).json()
            second = (await c.post(url, json=body)).json()
            assert first["folder"] == second["folder"] == str(tmp_path)
            session = url + "/" + first["id"]
            await c.post(session + "/send", json={"text": "Создай example.py"})
            assert (await finish(c, session))["status"] == "done"
            assert (tmp_path / "example.py").read_text() == "x = 1"

    asyncio.run(run())
