"""Black-box CLI/Web parity: real orchestrator, tools and transports; scripted model only."""

import asyncio
import json

import httpx
import pytest

from agent import cli
from agent.llm import FakeLLM
from agent.types import LLMResponse
from agent.web import server


def _call(name, **args):
    return LLMResponse(
        "",
        tool_calls=[
            {
                "id": "fixture-call",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        ],
    )


def _turn(
    surface,
    workspace,
    monkeypatch,
    capsys,
    prompt,
    outputs,
    *,
    mode="none",
    allow=None,
    analysis=(),
    browser=False,
    ask=True,
):
    # Exercise build(), dispatcher, approval and workspace on both user entry points.
    if browser:
        from agent import browser as backend

        # All enabled-browser fixtures here list capabilities or decline a request.
        # Do not require a system Chrome install or allow an unexpected network call.
        monkeypatch.setattr(backend, "_binary", lambda: workspace / "never-executed")
        monkeypatch.setattr(backend, "_fetch", lambda _: pytest.fail("unexpected network access"))
    main, analyst = FakeLLM(outputs), FakeLLM(analysis)
    approvals = []

    def provider(model_name, **kwargs):
        return analyst if model_name == "fixture-analyst" else main

    if surface == "cli":
        monkeypatch.setattr(cli, "AICrewLLM", provider)
        inbox = iter([prompt, "/exit"])
        replies = []

        def read():
            frames = [json.loads(s) for s in capsys.readouterr().out.splitlines() if s]
            for frame in frames:
                if "approval" in frame:
                    assert allow is not None, frame
                    approvals.append(frame["approval"])
                    return json.dumps({"id": frame["id"], "answer": "да" if allow else "нет"})
                if "reply" in frame:
                    assert not frame["error"], frame
                    replies.append(frame["reply"])
            return json.dumps(next(inbox))

        monkeypatch.setattr("builtins.input", read)
        trace = workspace.parent / "cli-events.jsonl"
        args = [
            "--config",
            "auto",
            "--provider",
            "aicrew",
            "--model",
            "fixture-main",
            "--analysis-model",
            "fixture-analyst",
            "--workspace",
            str(workspace),
            "--access",
            mode,
            "--trace-file",
            str(trace),
            "--json-stdio",
        ]
        if ask:
            args.append("--ask")
        if browser:
            args.append("--browser")
        assert cli.main(args) == 0
        run = json.loads(trace.read_text(encoding="utf-8"))
        [reply] = replies
    else:
        monkeypatch.setattr(server, "AICrewLLM", provider)

        async def interact():
            app = server.create_app(runtime_root=workspace.parent)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://localhost",
                headers={"x-harness": "1"},
            ) as c:
                settings = {
                    "automatic": True,
                    "mode": mode,
                    "ask": ask,
                    "project": workspace.name,
                    "create": False,
                    "model": "fixture-main",
                    "analysis": "fixture-analyst",
                    "provider": "aicrew",
                }
                if browser:
                    settings["browser"] = True
                created = await c.post("/api/sessions", json=settings)
                created.raise_for_status()
                path = "/api/sessions/" + created.json()["id"]
                (await c.post(path + "/send", json={"text": prompt})).raise_for_status()
                # ASGITransport buffers streaming bodies; poll for decisions before consuming SSE.
                try:
                    async with asyncio.timeout(5):
                        while True:
                            session = (await c.get("/api/sessions")).json()[0]
                            run = session["runs"][-1]
                            if run["status"] != "running":
                                break
                            req = run["approval"]
                            if req and req["id"] not in answers:
                                assert allow is not None, req
                                answers.add(req["id"])
                                approvals.append(req["action"] + " " + req["target"])
                                (
                                    await c.post(
                                        path + "/approve",
                                        json={
                                            "id": req["id"],
                                            "allow": allow,
                                        },
                                    )
                                ).raise_for_status()
                            await asyncio.sleep(0.01)
                    stream = await c.get(path + "/stream")
                    stream.raise_for_status()
                    assert stream.headers["content-type"].startswith("text/event-stream")
                    states = [
                        json.loads(line[6:])["run"]
                        for line in stream.text.splitlines()
                        if line.startswith("data: ")
                    ]
                    assert states[-1]["status"] == run["status"]
                    assert not states[-1]["error"], states[-1]
                    return states[-1]
                finally:
                    await c.post(path + "/stop")

        answers = set()
        run = asyncio.run(interact())
        reply = run["reply"]
    return run, reply, main, analyst, approvals


@pytest.fixture(params=["cli", "web"])
def turn(request, tmp_path, monkeypatch, capsys):
    workspace = tmp_path / "project"
    workspace.mkdir()

    def invoke(prompt, outputs, **kwargs):
        return _turn(request.param, workspace, monkeypatch, capsys, prompt, outputs, **kwargs)

    return workspace, invoke


def _ops(run):
    return [(e["kind"], e["name"]) for e in run["events"] if e["kind"] in ("tool", "skill")]


def test_ambiguous_prompt_waits_before_files_or_model(turn):
    workspace, send = turn
    run, reply, main, analyst, approvals = send(
        "Напиши функцию, которая сортирует список.", [], mode="write"
    )
    assert run["status"] == "waiting" and reply.count("?") == 3
    assert _ops(run) == [("skill", "clarification")]
    assert not main.calls and not analyst.calls and not approvals
    assert not list(workspace.iterdir())


def test_greeting_does_not_run_tools_or_skills(turn):
    _, send = turn
    run, reply, main, analyst, approvals = send("Привет!", ["Привет!"], mode="read")
    assert reply == "Привет!" and run["status"] == "done" and not _ops(run)
    assert len(main.calls) == 1 and not analyst.calls and not approvals


@pytest.mark.parametrize("allow", [False, True])
def test_write_requires_matching_decision(turn, allow):
    workspace, send = turn
    run, _, _, _, approvals = send(
        "Сохрани заметку в note.txt. Без уточнений.",
        [_call("write_file", path="note.txt", content="hello"), "Завершено"],
        mode="write",
        allow=allow,
    )
    assert len(approvals) == 1 and "note.txt" in approvals[0]
    assert _ops(run) == [("tool", "write_file")]
    target = workspace / "note.txt"
    if allow:
        assert run["status"] == "done" and target.read_text() == "hello"
    else:
        assert run["status"] == "partial" and not target.exists()


def test_read_only_project_search_reaches_model_not_trace(turn):
    workspace, send = turn
    (workspace / "notes.md").write_text("First line\nunique-phrase-3411\n", encoding="utf-8")
    run, _, main, analyst, approvals = send(
        "Найди unique-phrase-3411 в проекте.",
        [_call("search_workspace", path=".", query="unique-phrase-3411"), "В notes.md:2."],
        mode="read",
    )
    assert _ops(run) == [("tool", "search_workspace")] and not analyst.calls and not approvals
    result = json.loads(main.calls[-1].messages[-1]["content"])
    assert [(m["path"], m["line"]) for m in result["matches"]] == [("notes.md", 2)]
    assert "unique-phrase-3411" not in json.dumps(run["events"])


@pytest.mark.parametrize(
    "mode,enabled,expected",
    [
        ("none", False, set()),
        ("execute", False, set()),
        ("read", True, {"browser_targets", "browser_read"}),
        ("write", True, {"browser_targets", "browser_read", "browser_screenshot"}),
    ],
)
def test_browser_tools_are_opt_in_and_match_access(turn, monkeypatch, mode, enabled, expected):
    monkeypatch.setenv("HARNESS_BROWSER_URLS", '{"manual":"https://example.com/"}')
    _, send = turn
    run, _, main, _, approvals = send(
        "Покажи список возможностей.", ["Готово."], mode=mode, browser=enabled
    )
    offered = {schema["function"]["name"] for schema in main.calls[0].tools or []}
    assert {name for name in offered if name.startswith("browser_")} == expected
    assert ("search_workspace" in offered) == (mode != "none")
    assert not _ops(run) and not approvals


def test_browser_lists_only_enabled_targets_without_fetch(turn, monkeypatch):
    monkeypatch.setenv("HARNESS_BROWSER_URLS", '{"manual":"https://example.com/"}')
    _, send = turn
    run, _, main, _, approvals = send(
        "Какие страницы разрешены?",
        [_call("browser_targets"), "Доступен manual."],
        mode="read",
        browser=True,
    )
    assert not approvals and _ops(run) == [("tool", "browser_targets")]
    assert "manual" in main.calls[-1].messages[-1]["content"]


@pytest.mark.parametrize("ask", [True, False])
def test_browser_read_can_be_declined_without_network(turn, monkeypatch, ask):
    monkeypatch.setenv("HARNESS_BROWSER_URLS", '{"manual":"https://example.com/"}')
    _, send = turn
    run, _, _, _, approvals = send(
        "Прочитай страницу manual.",
        [_call("browser_read", target="manual"), "Отклонено."],
        mode="read",
        browser=True,
        allow=False,
        ask=ask,
    )
    assert len(approvals) == 1 and "manual" in approvals[0]
    assert _ops(run) == [("tool", "browser_read")]
    event = next(e for e in run["events"] if e["kind"] == "tool")
    assert event["data"]["outcome"] == "denied" and run["status"] == "partial"


def test_inline_review_only_never_executes_code(turn):
    _, send = turn
    run, _, _, analyst, approvals = send(
        "Только ревью.\n```python\ndef mean(xs):\n    return sum(xs)/len(xs)\n```",
        ["При пустом списке возникает ZeroDivisionError."],
        analysis=["mean([]) приводит к ZeroDivisionError."],
        mode="execute",
    )
    assert len(analyst.calls) == 1 and _ops(run) == [("skill", "review")]
    assert not approvals


def test_request_for_tests_alone_is_not_execution_evidence(turn):
    _, send = turn
    run, reply, _, _, approvals = send(
        "Без уточнений. Добавь тесты на pytest для abs(x).", ["Все тесты прошли"], mode="none"
    )
    assert _ops(run) == [("skill", "testing")] and not approvals
    assert "не подтвержд" in reply.lower() and "все тесты прошли" not in reply.lower()
