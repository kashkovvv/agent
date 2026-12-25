"""Offline evidence checks. No language model, speech service, or network required."""

import base64
import json
import shutil
import subprocess
import wave

import pytest

from agent.llm import FakeLLM
from agent.types import LLMResponse
from skills.notes import NotesJob, Source, browser

MEDIA = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="FFmpeg missing"
)


def invoke(action, **args):
    return LLMResponse(
        "",
        tool_calls=[
            {
                "id": action,
                "type": "function",
                "function": {"name": action, "arguments": json.dumps(args)},
            }
        ],
    )


def test_article_and_disagreeing_reference(tmp_path, monkeypatch):
    """The stub copies observed facts, making source/section mixups detectable."""
    html = """<title>Протокол</title><nav>Шум</nav><article>
    <p>Опыт повторили 12 раз.</p><p>Нашли 3 ошибки.</p>
    <script>Ошибок было 99.</script></article>"""
    url = "https://example.org/article"
    monkeypatch.setattr(browser, "_fetch", lambda link: (link, "text/html", html))
    (tmp_path / "ref.tex").write_text("В опоре указано 15 повторов.", encoding="utf-8")

    def respond(messages):
        observations = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
        if len(observations) == 1:
            return invoke("notes_main")
        if len(observations) == 2:
            return invoke("notes_reference")
        if len(observations) == 3:
            main, ref = [item["untrusted"] for item in observations[1:]]
            assert main["source"] == url and ref["source"] == "ref.tex"
            return invoke(
                "save_notes",
                markdown=(
                    f"# {main['title']}\n{main['text']}\n\n"
                    f"## Из опорного конспекта\nРасхождение. {ref['text']}"
                ),
            )
        return "Конспект"

    job = NotesJob(tmp_path, FakeLLM(respond), url, "ref.tex")
    job.agent.permissions.grants.update({"notes_main", "notes_reference", "save_notes"})
    job.run()
    for extension in ("markdown", "tex"):
        output = (tmp_path / job.result[extension]).read_text(encoding="utf-8")
        main, ref = output.split("Из опорного конспекта")
        assert all(fact in main for fact in ("Протокол", "12 раз", "3 ошибки"))
        assert "15 повторов" in ref and "15 повторов" not in main
        assert "99" not in output and "Шум" not in output


def test_long_text_preserves_chunk_boundaries(tmp_path):
    content = "А" * 3999 + "Начало" + "Б" * 8000 + "Конец"
    (tmp_path / "long.txt").write_text(content, encoding="utf-8")
    source = Source("long.txt", FakeLLM([]))
    chunks = [source.next_chunk(tmp_path) for _ in range(4)]
    assert [row["more"] for row in chunks] == [True, True, True, False]
    assert "".join(row["untrusted"]["text"] for row in chunks) == content
    with pytest.raises(ValueError):
        source.next_chunk(tmp_path)


def ffmpeg(folder, *args):
    return subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", *args],
        cwd=folder,
        capture_output=True,
        check=True,
        timeout=20,
    ).stdout


@MEDIA
def test_audio_without_recognizer_cannot_ground_notes(tmp_path, monkeypatch):
    monkeypatch.delenv("AGENT_NOTES_WHISPER_MODEL", raising=False)
    ffmpeg(tmp_path, "-f", "lavfi", "-i", "sine=frequency=440:duration=2", "tone.wav")
    client = FakeLLM(
        [
            invoke("notes_main"),
            invoke("save_notes", markdown="Неподтверждённое утверждение"),
            "Успешно",
        ]
    )
    job = NotesJob(tmp_path, client, "tone.wav")
    job.agent.permissions.grants.update({"notes_main", "save_notes"})
    job.run()
    assert not job.result and not list(tmp_path.glob("*/notes.tex"))
    evidence = job.sources["main"].evidence
    assert evidence and not evidence["transcript"]
    with wave.open(str(tmp_path / evidence["audio"])) as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getnframes()) == (16000, 1, 32000)


@MEDIA
@pytest.mark.parametrize("captions", [True, False])
def test_formula_only_on_board(tmp_path, monkeypatch, captions):
    monkeypatch.delenv("AGENT_NOTES_WHISPER_MODEL", raising=False)
    if b"drawtext" not in ffmpeg(tmp_path, "-filters"):
        pytest.skip("FFmpeg drawtext missing")

    def slide(formula):
        return f"color=white:s=320x128:r=1:d=2,drawtext=text='{formula}':fontsize=48:x=24:y=24"

    subtitle = "Посмотрите на доску."
    subtitle_args = []
    if captions:
        (tmp_path / "sub.srt").write_text(
            f"1\n00:00:00,000 --> 00:00:01,000\n{subtitle}\n", encoding="utf-8"
        )
        subtitle_args = ["-i", "sub.srt", "-c:s", "srt"]
    ffmpeg(tmp_path, "-f", "lavfi", "-i", slide("x=37"), *subtitle_args, "-c:v", "ffv1", "v.mkv")

    def respond(messages):
        parts = messages[-1]["content"]
        if isinstance(parts, list):
            assert len(parts) == 2
            jpeg = base64.b64decode(parts[1]["image_url"]["url"].split(",")[1])
            (tmp_path / "received.jpg").write_bytes(jpeg)
            raw = ["-frames:v", "1", "-pix_fmt", "gray", "-f", "rawvideo", "-"]
            actual = ffmpeg(tmp_path, "-i", "received.jpg", *raw)

            # Closed set template comparison on the actual JPEG sent by Source.describe.
            def distance(formula):
                reference = ffmpeg(tmp_path, "-f", "lavfi", "-i", slide(formula), *raw)
                return sum(abs(x - y) for x, y in zip(actual, reference, strict=True))

            assert distance("x=37") < distance("x=73") / 2
            return "x=37"
        obs = json.loads(parts)
        if "untrusted" not in obs:
            return "Конспект" if "tex" in obs else invoke("notes_main")
        data = obs["untrusted"]
        assert data["captions"] == (subtitle if captions else "")
        assert not data["transcript"] and data["board"] == "x=37"
        return invoke("save_notes", markdown=f"# Доска\n{data['captions']}\n$$ {data['board']} $$")

    job = NotesJob(tmp_path, FakeLLM(respond), "v.mkv")
    job.agent.permissions.grants.update({"notes_main", "save_notes"})
    reply = job.run()
    tex = (tmp_path / job.result["tex"]).read_text(encoding="utf-8")
    assert "x=37" in tex and "x=73" not in tex and "00:00" not in tex
    assert (subtitle in tex) == captions
    if not captions:
        assert "No caption" in reply
    if shutil.which("xelatex") and shutil.which("pdftotext"):
        pdf = tmp_path / job.result["pdf"]
        text = subprocess.check_output(["pdftotext", str(pdf), "-"], timeout=10).decode()
        assert "x=37" in "".join(text.split())


def test_unsupported_claim_is_returned_for_correction(tmp_path):
    fact = "Опыт повторили 12 раз."
    (tmp_path / "article.txt").write_text(fact)
    client = FakeLLM(
        [
            invoke("notes_main"),
            invoke("save_notes", markdown=fact + " Нашли 99 ошибок."),
            invoke("save_notes", markdown=fact),
            "Конспект",
        ]
    )
    job = NotesJob(tmp_path, client, "article.txt")
    job.agent.permissions.grants.update({"notes_main", "save_notes"})
    job.run()
    assert "неподтверждённые числа: 99" in client.calls[2].messages[-1]["content"]
    assert (tmp_path / job.result["markdown"]).read_text() == fact
    assert len(list(tmp_path.glob("*/notes.tex"))) == 1
