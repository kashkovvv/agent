"""Drive the ordinary CLI and web permission protocol offline."""

import asyncio
import json
import shutil
import sys

import httpx
import pytest

from agent import cli
from agent.llm import FakeLLM
from agent.types import LLMResponse
from agent.web import server
from skills.notes import NotesJob, browser, media


def call(name, **args):
    return LLMResponse(
        "",
        tool_calls=[
            {
                "type": "function",
                "id": name,
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        ],
    )


def scripted():
    return FakeLLM(
        [
            call("notes_main"),
            call("notes_reference"),
            call("save_notes", markdown="# Лекция\nФакт\n## Из опорного конспекта\nПример"),
            "Отчёт",
        ]
    )


def article(workspace, url):
    assert url == "https://example.org"
    return {"text": "Факт", "url": url}


def test_cli(tmp_path, monkeypatch, capsys):
    (tmp_path / "outline.tex").write_text("Пример")
    client = scripted()
    monkeypatch.setattr(cli, "AICrewLLM", lambda model_name, timeout: client)
    monkeypatch.setattr(browser, "read_web_page", article)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    questions = []

    def yes(question):
        questions.append(question)
        return "да"

    monkeypatch.setattr("builtins.input", yes)
    code = cli.main(
        [
            "--provider",
            "aicrew",
            "--model",
            "nemo-fast",
            "--notes",
            "https://example.org",
            "--workspace",
            str(tmp_path),
            "--reference",
            "outline.tex",
        ]
    )
    output = capsys.readouterr().out
    assert len(questions) == 3 and "outline.tex" in questions[1]
    assert "notes.tex" in output and "Факт" in client.calls[1].messages[-1]["content"]
    if shutil.which("xelatex"):
        assert code == 0 and "notes.pdf" in output


@pytest.mark.parametrize("deny", [False, True])
def test_web(tmp_path, monkeypatch, deny):
    client = FakeLLM([call("notes_main"), "PDF готов"]) if deny else scripted()
    monkeypatch.setattr(server, "AICrewLLM", lambda *a, **kw: client)
    monkeypatch.setattr(browser, "read_web_page", article)

    async def run():
        app = server.create_app(runtime_root=tmp_path)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://localhost",
            headers={"x-harness": "1"},
        ) as c:
            response = await c.post(
                "/api/sessions", json={"automatic": True, "project": "course", "mode": "write"}
            )
            path = "/api/sessions/" + response.json()["id"]
            (tmp_path / "course" / "outline.tex").write_text("Пример")
            body = {
                "text": "Конспект",
                "notes": {"source": "https://example.org", "reference": "outline.tex"},
            }
            assert (await c.post(path + "/send", json=body)).status_code == 200
            actions = []
            for _ in range(500):
                current = (await c.get("/api/sessions")).json()[0]["runs"][-1]
                if current["status"] != "running":
                    break
                if (a := current["approval"]) and a["action"] not in actions:
                    actions.append(a["action"])
                    assert (
                        await c.post(path + "/approve", json={"id": a["id"], "allow": not deny})
                    ).is_success
                await asyncio.sleep(0.01)
            assert actions == (
                ["notes_main"] if deny else ["notes_main", "notes_reference", "save_notes"]
            )
            if deny:
                assert current["status"] == "partial" and not current["artifacts"]
                assert "PDF готов" not in current["reply"]
                return
            assert current["status"] in ("done", "partial")
            base = path + "/notes/" + current["id"] + "/"
            assert "Факт" in (await c.get(base + "tex")).content.decode()
            if shutil.which("xelatex"):
                assert (await c.get(base + "pdf")).content.startswith(b"%PDF")
            assert (await c.get(base + "outline.tex")).status_code == 404
            tex = next((tmp_path / "course").glob("notes-*/notes.tex"))
            tex.unlink()
            tex.symlink_to(tmp_path / "course" / "outline.tex")
            assert (await c.get(base + "tex")).status_code == 410
            await c.post(path + "/permissions", json={"mode": "read", "ask": False})
            assert (await c.post(path + "/send", json=body)).status_code == 400

    asyncio.run(run())


def test_video_never_uses_page_footer(tmp_path, monkeypatch):
    monkeypatch.setattr(browser, "read_web_page", lambda *a, **k: pytest.fail("HTML fallback"))
    monkeypatch.setattr(media, "collect_media", lambda *a, **k: {"warnings": ["Video unavailable"]})
    job = NotesJob(
        tmp_path,
        FakeLLM([call("notes_main"), "Готово"]),
        "https://www.youtube.com/watch?v=qItHh-X1sp8",
    )
    job.agent.permissions.grants.add("notes_main")
    assert "Video unavailable" in job.run() and not job.result


if __name__ == "__main__":
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from unittest.mock import patch

    import uvicorn

    root = Path("workspace")
    root.mkdir(exist_ok=True)
    with (
        TemporaryDirectory(dir=root) as folder,
        patch.object(server, "AICrewLLM", side_effect=lambda *a, **kw: scripted()),
        patch.object(server, "OpenAICompatLLM", side_effect=lambda *a, **kw: scripted()),
        patch("skills.notes.browser.read_web_page", article),
    ):
        uvicorn.run(
            server.create_app(runtime_root=Path(folder).resolve()),
            host="127.0.0.1",
            port=8767,
            access_log=False,
        )
