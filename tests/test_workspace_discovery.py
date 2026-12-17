import io
import json
import os
import sys
from pathlib import Path

import pytest

from agent import cli
from agent import workspace_discovery as scan
from agent.config import build_agent, load_config
from agent.llm import FakeLLM
from agent.types import LLMResponse
from agent.workspaces import access


def test_tree_and_literal_search_with_private_entries(tmp_path: Path) -> None:
    project = tmp_path / "project"
    src = project / "src"
    src.mkdir(parents=True)
    (src / "main.py").write_text("value = 1\n" + "аб" * 150 + "Straße [demo]")
    (src / "plain.txt").write_text("Straße demo")
    (src / "raw.py").write_bytes(b"demo\x00")
    (src / "bad.txt").write_bytes(b"demo\xff")
    (project / "credentials.json").write_text('{"label":"Straße [demo]"}')
    (project / ".env").write_text("Straße [demo]")
    (project / "node_modules").mkdir()
    (project / "node_modules" / "fake.js").write_text("Straße [demo]")
    outside = tmp_path / "private.txt"
    outside.write_text("Straße [demo]")
    (src / "alias.txt").symlink_to(outside)
    (project / "other").symlink_to(tmp_path, target_is_directory=True)
    os.link(outside, src / "linked.txt")
    os.mkfifo(src / "fifo.txt")

    assert scan.list_workspace(project, path=".", depth="1")["entries"] == [
        {"path": "src", "kind": "directory"}
    ]
    listed = scan.list_workspace(project, path=".", depth="2")
    assert [entry["path"] for entry in listed["entries"]] == [
        "src", "src/bad.txt", "src/main.py", "src/plain.txt", "src/raw.py",
    ]
    results = scan.search_workspace(project, path="src", query="STRASSE [demo]")
    assert not results["truncated"]
    assert [(m["path"], m["line"]) for m in results["matches"]] == [("src/main.py", 2)]
    assert results["matches"][0]["preview"].startswith("…")
    assert "Straße [demo]" in results["matches"][0]["preview"]


@pytest.mark.parametrize("relative", ["../", "/etc", ".git", ".env", "other", "x\\y"])
def test_discovery_rejects_outside_and_protected_roots(tmp_path: Path, relative: str) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / "other").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="Restricted|symbolic|bounded"):
        scan.list_workspace(project, path=relative, depth="1")
    with pytest.raises(ValueError, match="Restricted|symbolic|bounded"):
        scan.search_workspace(project, path=relative, query="probe")


def test_search_masking_and_budgets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "settings.txt").write_text("api_key=ordinary-test-text\nprobe\nprobe\n")
    protected = scan.search_workspace(tmp_path, path=".", query="ordinary-test-text")
    assert protected["matches"] == [
        {"path": "settings.txt", "line": 1, "preview": "[potential credential redacted]"}
    ]
    monkeypatch.setattr(scan, "MAX_RESULTS", 1)
    results = scan.search_workspace(tmp_path, path=".", query="probe")
    assert len(results["matches"]) == 1 and results["truncated"]
    monkeypatch.setattr(scan, "MAX_SEARCH_BYTES", 8)
    results = scan.search_workspace(tmp_path, path=".", query="probe")
    assert results["matches"] == [] and results["truncated"]
    monkeypatch.setattr(scan, "MAX_ENTRIES", 1)
    (tmp_path / "more.txt").touch()
    listing = scan.list_workspace(tmp_path, path=".", depth="1")
    assert listing["scanned_entries"] == 1 and listing["truncated"]


def _request() -> LLMResponse:
    return LLMResponse("", tool_calls=[{
        "id": "find-sentinel", "type": "function",
        "function": {
            "name": "search_workspace",
            "arguments": json.dumps({"path": ".", "query": "SENTINEL"}),
        },
    }])


def test_cli_auto_read_search_entrypoint_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "app.py").write_text("MESSAGE = 'SENTINEL'\n")
    fake = FakeLLM([_request(), "Готово"])
    monkeypatch.setattr(cli, "AICrewLLM", lambda *_, **__: fake)
    monkeypatch.setattr(
        sys, "stdin", io.StringIO(json.dumps("Найди SENTINEL") + "\n" + json.dumps("/exit") + "\n"),
    )
    rc = cli.main([
        "--provider", "aicrew", "--model", "offline-model", "--config", "auto", "--access",
        "read", "--workspace", str(tmp_path), "--json-stdio", "--no-cache",
    ])
    assert rc == 0
    assert "Готово" in capsys.readouterr().out
    assert fake.calls[0].tools
    names = {tool["function"]["name"] for tool in fake.calls[0].tools}
    assert {"list_workspace", "search_workspace"} <= names
    assert not {"write_file", "run_tests"} & names
    assert json.loads(fake.calls[1].messages[-1]["content"])["matches"] == [
        {"path": "app.py", "line": 1, "preview": "MESSAGE = 'SENTINEL'"}
    ]


def test_access_and_trace_do_not_leak_previews(tmp_path: Path) -> None:
    (tmp_path / "app.txt").write_text("SENTINEL")
    assert not {"list_workspace", "search_workspace"} & set(access("none"))
    config = load_config("auto")
    config.tools = access("read")
    fake = FakeLLM([_request(), "Готово"])
    agent = build_agent(config, fake, workspace=tmp_path)
    agent.send("Найди SENTINEL")
    assert fake.calls[0].tools
    names = {tool["function"]["name"] for tool in fake.calls[0].tools}
    assert "search_workspace" in names and "write_file" not in names
    event = next(e for e in agent.trace if e.name == "search_workspace")
    assert event.status == "ok" and event.data["matches_found"] == 1
    assert "matches" not in event.data and "SENTINEL" not in str(event.data)
