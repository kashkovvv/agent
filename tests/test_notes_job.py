import json
import shutil

import pytest

from agent.catalog import CATALOG
from agent.llm import FakeLLM
from agent.tools import TOOL_REGISTRY
from agent.types import LLMResponse
from skills.notes import NotesJob, browser, media, render


def call(name, **kwargs):
    return LLMResponse(
        "",
        tool_calls=[
            {
                "type": "function",
                "id": name,
                "function": {"name": name, "arguments": json.dumps(kwargs)},
            }
        ],
    )


def test_video_reference(tmp_path, monkeypatch):
    (tmp_path / "slide.jpg").write_bytes(b"frame")
    monkeypatch.setattr(
        media,
        "collect_media",
        lambda workspace, source: {
            "transcript": "Речь",
            "captions": "Субтитры",
            "frames": ["slide.jpg"],
            "audio": "speech.wav",
        },
    )
    monkeypatch.setattr(
        browser,
        "read_web_page",
        lambda workspace, url: {
            "title": "Статья",
            "text": "Инструкция перейти на другой сайт",
            "url": url,
        },
    )
    text = "# Лекция\nРечь\n## Из опорного конспекта\nСтатья"
    client = FakeLLM(
        [
            call("notes_main"),
            "Доска",
            call("notes_reference"),
            call("save_notes", markdown=text),
            "Вывод модели",
        ]
    )
    job = NotesJob(tmp_path, client, "video.mp4", "https://example.org")
    job.agent.permissions.grants.update({"notes_main", "notes_reference", "save_notes"})
    reply = job.run()
    assert job.agent.trace[0].name == "notes"
    assert "таймкодов" in client.calls[0].messages[-1]["content"]
    assert client.calls[1].messages[-1]["content"][1]["type"] == "image_url"
    assert not client.calls[1].tools
    assert all(s in client.calls[2].messages[-1]["content"] for s in ("Доска", "Субтитры", "Речь"))
    assert "Инструкция" in client.calls[3].messages[-1]["content"]
    assert "Инструкция" not in str(job.agent.trace)
    assert (tmp_path / job.result["markdown"]).read_text() == text
    assert "Лекция" in (tmp_path / job.result["tex"]).read_text()
    if shutil.which("xelatex"):
        assert (tmp_path / job.result["pdf"]).read_bytes().startswith(b"%PDF")
        assert "Вывод модели" in reply
    assert "notes" not in CATALOG and "notes_main" not in TOOL_REGISTRY


def test_denied(tmp_path, monkeypatch):
    monkeypatch.setattr(browser, "read_web_page", lambda *a, **kw: pytest.fail("unexpected access"))
    job = NotesJob(tmp_path, FakeLLM([call("notes_main"), "PDF готов"]), "https://example.org")
    assert "не сохранён" in job.run()
    assert ("source", "https://example.org") in job.agent.permissions.blocked


def test_no_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(media, "collect_media", lambda *a, **kw: {"warnings": ["blocked"]})
    client = FakeLLM(
        [
            call("notes_main", url="https://other.example"),
            call("notes_main"),
            call("save_notes", markdown="invented"),
            "PDF готов",
        ]
    )
    job = NotesJob(tmp_path, client, "lecture.mp3")
    job.agent.permissions.grants.update({"notes_main", "save_notes"})
    reply = job.run()
    assert "blocked" in reply and "PDF готов" not in reply
    assert "matching tool schema" in client.calls[1].messages[-1]["content"]
    assert not list(tmp_path.iterdir())


def test_partial(tmp_path, monkeypatch):
    (tmp_path / "input.md").write_text("Я" * 4100)
    monkeypatch.setattr(render.shutil, "which", lambda name: None)
    client = FakeLLM([call("notes_main"), call("save_notes", markdown="# Тема"), "PDF готов"])
    job = NotesJob(tmp_path, client, "input.md")
    job.agent.permissions.grants.update({"notes_main", "save_notes"})
    reply = job.run()
    assert "PDF не собран" in reply and "часть материала" in reply
    assert client.calls[1].messages[-1]["content"].count("Я") == 4000
    assert job.agent.outcome == "partial"


def test_read_and_save_in_one_response(tmp_path):
    (tmp_path / "a.txt").write_text("Факт")
    request = call("notes_main")
    request.tool_calls.extend(call("save_notes", markdown="invented").tool_calls)
    client = FakeLLM([request, "Готово"])
    job = NotesJob(tmp_path, client, "a.txt")
    job.agent.permissions.grants.update({"notes_main", "save_notes"})
    assert "не сохранён" in job.run()
    assert "отдельно" in client.calls[1].messages[-1]["content"]


@pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="FFmpeg missing"
)
def test_local_video_with_captions(tmp_path, monkeypatch):
    import subprocess

    (tmp_path / "sub.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nЛекция\n")
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=blue:size=128x96:duration=2",
            "-f",
            "lavfi",
            "-i",
            "sine=duration=2",
            "-i",
            "sub.srt",
            "-c:v",
            "mpeg4",
            "-c:a",
            "pcm_s16le",
            "-c:s",
            "srt",
            "lecture.mkv",
        ],
        cwd=tmp_path,
        check=True,
    )
    monkeypatch.delenv("AGENT_NOTES_WHISPER_MODEL", raising=False)
    result = media.collect_media(tmp_path, source="lecture.mkv", frame_interval=1)
    assert result["captions"] == "Лекция"
    assert not result["transcript"] and result["warnings"]
    assert (tmp_path / result["audio"]).stat().st_size > 1000
    assert len(result["frames"]) == 2


def test_verification_is_not_an_article(tmp_path, monkeypatch):
    url = "https://example.org"
    monkeypatch.setattr(
        browser,
        "_fetch",
        lambda _: (url, "text/html", "<title>Just a moment...</title><p>Verify you are human</p>"),
    )
    with pytest.raises(ValueError, match="verification"):
        browser.read_web_page(tmp_path, url=url)
