"""Bounded local evidence extraction for a notes job."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from agent.progress import stage

MAX_BYTES = 256 * 1024 * 1024
MAX_SECONDS = 2 * 60 * 60
MAX_FRAMES = 120
MAX_TEXT = 50_000
# Limit probing to ordinary audio/video containers, not playlists or file lists.
FORMAT_WHITELIST = "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,mp3,wav,aac,ogg,flac"
MEDIA_EXTENSIONS = {
    ".mp4", ".m4v", ".mov", ".webm", ".mkv", ".avi", ".mp3", ".m4a",
    ".wav", ".aac", ".ogg", ".oga", ".opus", ".flac",
}
PRIVATE_DIRS = {"secret", "secrets", "credentials", "private", "node_modules"}


def _public_video_url(source: str) -> str | None:
    """Rebuild known single-video URLs; never send arbitrary URL text to yt-dlp."""
    parsed = urlsplit(source)
    if not parsed.scheme:
        return None
    if parsed.scheme != "https" or parsed.username or parsed.password or parsed.port not in (None, 443):
        raise ValueError("Expected a public HTTPS video URL.")
    host = parsed.hostname
    path = parsed.path
    if host in {"youtube.com", "www.youtube.com", "m.youtube.com"}:
        if path == "/watch":
            item = parse_qs(parsed.query).get("v", [""])[0]
        elif path.startswith(("/shorts/", "/live/", "/embed/")):
            item = path.rstrip("/").rsplit("/", 1)[-1]
        else:
            item = ""
        if re.fullmatch(r"[A-Za-z0-9_-]{11}", item):
            return f"https://www.youtube.com/watch?v={item}"
    elif host == "youtu.be":
        item = path.strip("/")
        if re.fullmatch(r"[A-Za-z0-9_-]{11}", item):
            return f"https://www.youtube.com/watch?v={item}"
    elif host in {"rutube.ru", "www.rutube.ru"}:
        match = re.fullmatch(r"/(?:video/|play/embed/)([a-fA-F0-9]{32})/?", path)
        if match:
            return f"https://rutube.ru/video/{match[1]}/"
    elif host in {"vimeo.com", "www.vimeo.com", "player.vimeo.com"}:
        match = re.fullmatch(r"/(?:video/)?([0-9]{1,15})/?", path)
        if match:
            return f"https://vimeo.com/{match[1]}"
    raise ValueError("Expected a single public YouTube, Rutube, or Vimeo video.")


def _local_media(workspace: Path, source: str) -> Path:
    relative = Path(source)
    if relative.is_absolute() or not relative.parts or any(
        part.startswith(".") or part.casefold() in PRIVATE_DIRS for part in relative.parts
    ):
        raise ValueError("Media must be a non-hidden file inside the workspace.")
    target = workspace
    for part in relative.parts:
        target /= part
        if target.is_symlink():
            raise ValueError("Symlinks are not accepted as media paths.")
    if target.suffix.lower() not in MEDIA_EXTENSIONS or not target.is_file():
        raise ValueError("Expected an existing audio or video file.")
    if not 0 < target.stat().st_size <= MAX_BYTES:
        raise ValueError("Media size must be between 1 byte and 256 MiB.")
    return target


def _run(args: list[str], timeout: int, *, capture: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(
        args, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE if capture else subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, timeout=timeout, check=False,
    )


def _download(url: str, directory: Path, warnings: list[str]) -> Path | None:
    if importlib.util.find_spec("yt_dlp") is None:
        warnings.append("Video download unavailable: the optional yt-dlp package is not installed.")
        return None
    base = [
        sys.executable, "-m", "yt_dlp", "--ignore-config", "--no-playlist",
        "--no-cache-dir", "--socket-timeout", "10", "--retries", "1",
        "--fragment-retries", "1", "--max-filesize", "256M",
        "--match-filters", f"!is_live & duration <= {MAX_SECONDS}",
        "--output", str(directory / "source.%(ext)s"),
    ]
    try:
        status = _run(base + [
            "--skip-download", "--write-subs", "--write-auto-subs",
            "--sub-langs", "ru.*,en.*", "--sub-format", "vtt", "--", url,
        ], 60)
        if status.returncode:
            warnings.append("Some caption tracks could not be downloaded.")
    except (OSError, subprocess.TimeoutExpired):
        warnings.append("The caption request did not complete.")
    try:
        status = _run(base + [
            "--format", "b[height<=720]/bv*[height<=720]+ba/bestaudio", "--", url,
        ], 240)
        if not status.returncode:
            for item in sorted(directory.glob("source.*")):
                if (item.suffix.lower() in MEDIA_EXTENSIONS and not item.is_symlink()
                        and item.is_file() and 0 < item.stat().st_size <= MAX_BYTES):
                    return item
    except (OSError, subprocess.TimeoutExpired):
        pass
    warnings.append("The platform did not provide a usable video or audio download.")
    return None


def _caption_text(directory: Path) -> str:
    names = sorted(directory.glob("source.*.vtt"), key=lambda p: (
        not p.name.removeprefix("source.").startswith("ru"), p.name,
    ))
    for path in names:
        if path.is_symlink() or not path.is_file():
            continue
        with path.open(encoding="utf-8", errors="replace") as file:
            raw = file.read(MAX_TEXT * 4)
        lines = []
        previous = ""
        for block in re.split(r"\n\s*\n", raw):
            rows = block.splitlines()
            timing = next((i for i, row in enumerate(rows) if "-->" in row), None)
            if timing is None:
                continue
            text = re.sub(r"<[^>]*>", "", " ".join(rows[timing + 1:])).strip()
            if text and text != previous:
                lines.append(text)
                previous = text
        if lines:
            return "\n".join(lines)[:MAX_TEXT]
    return ""


def _stream_info(path: Path) -> tuple[float, bool, bool, bool]:
    result = _run([
        "ffprobe", "-v", "error", "-protocol_whitelist", "file,pipe",
        "-format_whitelist", FORMAT_WHITELIST,
        "-show_entries", "format=duration:stream=codec_type:stream_disposition=attached_pic",
        "-of", "json", str(path),
    ], 30, capture=True)
    if result.returncode or len(result.stdout) > 1_000_000:
        raise ValueError("Unable to inspect media.")
    payload = json.loads(result.stdout)
    duration = float(payload.get("format", {}).get("duration", 0))
    if not math.isfinite(duration) or not 0 < duration <= MAX_SECONDS:
        raise ValueError("Expected media with a known duration of at most two hours.")
    streams = payload.get("streams", [])
    has_video = any(
        s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")
        for s in streams
    )
    return (duration, any(s.get("codec_type") == "audio" for s in streams), has_video,
            any(s.get("codec_type") == "subtitle" for s in streams))


def _extract(path: Path, options: list[str], timeout: int) -> bool:
    try:
        result = _run([
            "ffmpeg", "-nostdin", "-v", "error", "-n", "-protocol_whitelist", "file,pipe",
            "-format_whitelist", FORMAT_WHITELIST, "-i", str(path), *options,
        ], timeout)
        return not result.returncode
    except (OSError, subprocess.TimeoutExpired):
        return False


def _transcribe(audio: Path, warnings: list[str]) -> str:
    configured = os.environ.get("AGENT_NOTES_WHISPER_MODEL")
    if not configured or not Path(configured).expanduser().is_dir() or importlib.util.find_spec("faster_whisper") is None:
        warnings.append("Audio saved but not transcribed: install faster-whisper and configure a local model.")
        return ""
    model = str(Path(configured).expanduser().resolve())
    script = """
import sys
from faster_whisper import WhisperModel
model = WhisperModel(sys.argv[1], device="cpu", compute_type="int8", local_files_only=True)
segments, _ = model.transcribe(sys.argv[2], vad_filter=True)
limit = int(sys.argv[3])
for segment in segments:
    text = segment.text.strip()[:limit]
    if text:
        print(text)
        limit -= len(text) + 1
    if limit <= 0:
        break
"""
    try:
        result = _run([sys.executable, "-c", script, model, str(audio), str(MAX_TEXT)], 900, capture=True)
        if not result.returncode:
            text = result.stdout.decode("utf-8", errors="replace").strip()[:MAX_TEXT]
            if text:
                return text
    except (OSError, subprocess.TimeoutExpired):
        pass
    warnings.append("Local speech recognition did not return a usable transcript.")
    return ""


def collect_media(workspace: Path, *, source: str, frame_interval: int = 10) -> dict:
    """Collect captions, independently transcribe audio, and sample video frames."""
    workspace = workspace.resolve(strict=True)
    if not isinstance(frame_interval, int) or isinstance(frame_interval, bool) or not 1 <= frame_interval <= 120:
        raise ValueError("Frame interval must be an integer between 1 and 120 seconds.")
    if not isinstance(source, str) or not source or len(source) > 4096 or any(ord(c) < 32 for c in source):
        raise ValueError("Expected a media URL or a workspace-relative media path.")
    url = _public_video_url(source)
    local = None if url else _local_media(workspace, source)
    evidence = Path(tempfile.mkdtemp(prefix="notes-evidence-", dir=workspace))
    warnings: list[str] = []
    result = {
        "source": url or source, "captions": "", "transcript": "",
        "audio": None, "frames": [], "warnings": warnings,
    }
    with tempfile.TemporaryDirectory(prefix="media-input-", dir=evidence) as temporary:
        directory = Path(temporary)
        if url:
            stage("tool", "Получение субтитров и записи")
        media = _download(url, directory, warnings) if url else local
        result["captions"] = _caption_text(directory)
        if media is None:
            if not result["captions"]:
                warnings.append("No caption track was retrieved.")
            return result
        if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            warnings.append("Audio and frame extraction require ffmpeg and ffprobe.")
            return result
        try:
            duration, has_audio, has_video, has_subtitles = _stream_info(media)
        except (ValueError, OSError, TypeError, subprocess.TimeoutExpired):
            warnings.append("Cannot process media: its duration or streams could not be verified within the limits.")
            return result
        if not result["captions"] and has_subtitles:
            embedded = directory / "source.embedded.vtt"
            if _extract(media, ["-map", "0:s:0", "-vn", "-an", "-fs", "2M", str(embedded)], 90):
                result["captions"] = _caption_text(directory)
        if not result["captions"]:
            warnings.append("No caption track was retrieved.")
        if has_audio:
            stage("tool", "Извлечение звука")
            audio = evidence / "speech.wav"
            if _extract(media, ["-map", "0:a:0", "-vn", "-ac", "1", "-ar", "16000", "-t", str(MAX_SECONDS), str(audio)], 180):
                result["audio"] = str(audio.relative_to(workspace))
                stage("tool", "Проверка локального распознавания речи")
                result["transcript"] = _transcribe(audio, warnings)
            else:
                audio.unlink(missing_ok=True)
                warnings.append("Audio extraction did not complete.")
        else:
            warnings.append("The source has no audio stream.")
        if has_video:
            interval = max(frame_interval, math.ceil(duration / MAX_FRAMES))
            if interval > frame_interval:
                warnings.append(f"Frame interval increased to {interval} seconds to stay within the frame limit.")
            stage("tool", f"Извлечение кадров с шагом {interval} с")
            filter_expression = f"fps=1/{interval}:start_time=0:round=up,scale=min(1280\\,iw):-2"
            if _extract(media, [
                "-map", "0:V:0", "-an", "-vf", filter_expression, "-frames:v", str(MAX_FRAMES),
                "-q:v", "3", str(evidence / "frame-%04d.jpg"),
            ], 180):
                result["frames"] = [str(item.relative_to(workspace)) for item in sorted(evidence.glob("frame-*.jpg"))]
            else:
                for item in evidence.glob("frame-*.jpg"):
                    item.unlink()
            if not result["frames"]:
                warnings.append("No frames were produced.")
        else:
            warnings.append("The source has no video stream.")
    return result
