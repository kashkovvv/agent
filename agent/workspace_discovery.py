"""Small, read-only workspace discovery tools. File contents are untrusted data."""

import os
import re
import stat
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from time import monotonic

MAX_ENTRIES = 600
MAX_RESULTS = 60
MAX_FILES = 120
MAX_FILE_BYTES = 48 * 1024
MAX_SEARCH_BYTES = 768 * 1024
MAX_PREVIEW = 180
MAX_DEPTH = 6
SCAN_SECONDS = 1.0

# Discovery is deliberately narrower than explicitly opening a known file.
_SKIP_DIRS = {
    "__pycache__", "build", "dist", "node_modules", "vendor", "target", "coverage",
    "secrets", "credentials",
}
_PRIVATE_NAMES = {
    "credentials", "credentials.json", "secrets.json", "secrets.yml", "secrets.yaml",
    "secret.json", "secret.yml", "secret.yaml", "private_key", "id_rsa", "id_dsa",
    "id_ecdsa", "id_ed25519", "known_hosts", "htpasswd",
}
_PRIVATE_SUFFIXES = {".key", ".pem", ".p12", ".pfx", ".jks", ".keystore", ".kdbx"}
_TEXT = {
    ".py", ".pyi", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".c", ".h",
    ".cc", ".cpp", ".hpp", ".go", ".rs", ".java", ".kt", ".rb", ".php", ".sh",
    ".md", ".rst", ".txt", ".json", ".toml", ".yaml", ".yml", ".ini", ".cfg",
    ".sql", ".html", ".css", ".scss", ".xml",
}
_TEXT_NAMES = {"makefile", "dockerfile", "containerfile", "readme", "cmakelists.txt"}
_SECRET_LINE = re.compile(
    r"(?i)(?:\b(?:[\w-]*[_-])?(?:api[_-]?key|access[_-]?token|auth[_-]?token|"
    r"client[_-]?secret|secret[_-]?key|password|passwd|authorization)\b[\x22\x27]?\s*[:=]"
    r"|\b(?:bearer\s+\S{8,}|(?:sk|ghp|github_pat)_[\w-]{12,}|sk-[\w-]{12,})"
    r"|\b\w+://[^\s/@:]+:[^\s/@]+@)"
)


def _blocked(name: str) -> bool:
    folded = name.casefold()
    return (
        name.startswith(".")
        or len(name) > 120
        or not name.isprintable()
        or "\\" in name
        or folded in _SKIP_DIRS
        or folded in _PRIVATE_NAMES
        or folded.startswith(("credentials.", "secrets.", "id_ed25519", "id_rsa"))
        or PurePosixPath(folded).suffix in _PRIVATE_SUFFIXES
    )


def _relative(value: str) -> PurePosixPath:
    if (
        not isinstance(value, str)
        or not value.strip()
        or len(value) > 384
        or not value.isprintable()
        or "\\" in value
    ):
        raise ValueError("Expected a bounded relative workspace directory")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part == ".." or _blocked(part) for part in path.parts):
        raise ValueError("Restricted workspace directory")
    return path


def _directory_flags() -> int:
    if not all(hasattr(os, k) for k in ("O_DIRECTORY", "O_NOFOLLOW", "O_NONBLOCK")):
        raise ValueError("Safe workspace discovery requires a POSIX platform")
    return os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


@contextmanager
def _directory(workspace: Path, path: PurePosixPath) -> Iterator[tuple[int, int]]:
    flags = _directory_flags()
    fd = None
    try:
        try:
            if _blocked(workspace.resolve(strict=True).name):
                raise ValueError("Restricted workspace root")
            fd = os.open(workspace, flags)
            device = os.fstat(fd).st_dev
            for part in path.parts:
                child = os.open(part, flags, dir_fd=fd)
                os.close(fd)
                fd = child
                if os.fstat(fd).st_dev != device:
                    raise ValueError("Workspace discovery stays on the project filesystem")
        except OSError:
            raise ValueError("Workspace directory unavailable or symbolic link") from None
        yield fd, device
    finally:
        if fd is not None:
            os.close(fd)


@dataclass
class _Budget:
    until: float = field(default_factory=lambda: monotonic() + SCAN_SECONDS)
    visited: int = 0
    skipped: int = 0
    files: int = 0
    bytes_read: int = 0
    truncated: bool = False

    def timed_out(self) -> bool:
        if monotonic() >= self.until:
            self.truncated = True
            return True
        return False


def _entries(fd: int, device: int, budget: _Budget) -> list[tuple[str, bool]]:
    entries = []
    with os.scandir(fd) as scan:
        for entry in scan:
            if budget.timed_out() or budget.visited >= MAX_ENTRIES:
                budget.truncated = True
                break
            budget.visited += 1
            if _blocked(entry.name):
                budget.skipped += 1
                continue
            try:
                record = entry.stat(follow_symlinks=False)
            except OSError:
                budget.skipped += 1
                continue
            directory = stat.S_ISDIR(record.st_mode)
            regular = stat.S_ISREG(record.st_mode) and record.st_nlink == 1
            if record.st_dev != device or not (directory or regular):
                budget.skipped += 1
                continue
            entries.append((entry.name, directory))
    return sorted(entries)


def _walk(
    fd: int, at: PurePosixPath, device: int, budget: _Budget, depth: int, *, searching: bool,
) -> Generator[tuple[int, str, PurePosixPath, bool], None, None]:
    for name, directory in _entries(fd, device, budget):
        if budget.timed_out():
            return
        path = at / name
        if len(path.as_posix()) > 384:
            budget.truncated = True
            continue
        yield fd, name, path, directory
        if directory and depth > 1:
            if budget.visited >= MAX_ENTRIES:
                budget.truncated = True
                continue
            child = None
            try:
                child = os.open(name, _directory_flags(), dir_fd=fd)
                if os.fstat(child).st_dev != device:
                    budget.skipped += 1
                    continue
                yield from _walk(child, path, device, budget, depth - 1, searching=searching)
            except OSError:
                budget.skipped += 1
            finally:
                if child is not None:
                    os.close(child)
        elif directory and searching:
            budget.truncated = True


def list_workspace(workspace: Path, *, path: str, depth: str) -> dict:
    """List a bounded tree under one relative workspace directory."""
    if not isinstance(depth, str) or not re.fullmatch(r"[1-4]", depth):
        raise ValueError("Tree depth must be 1, 2, 3 or 4")
    root = _relative(path)
    budget = _Budget()
    entries: list[dict[str, str]] = []
    with _directory(workspace, root) as (fd, device):
        walk = _walk(fd, root, device, budget, int(depth), searching=False)
        try:
            for _, _, item, directory in walk:
                if len(entries) >= MAX_RESULTS:
                    budget.truncated = True
                    break
                entries.append({"path": item.as_posix(), "kind": "directory" if directory else "file"})
        finally:
            walk.close()
    return {
        "path": root.as_posix(), "entries": entries, "truncated": budget.truncated,
        "scanned_entries": budget.visited, "skipped_entries": budget.skipped,
    }


def _read(fd: int, name: str, device: int, budget: _Budget) -> str | None:
    try:
        child = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
    except OSError:
        return None
    try:
        current = os.fstat(child)
        if (
            current.st_dev != device
            or not stat.S_ISREG(current.st_mode)
            or current.st_nlink != 1
            or current.st_size > MAX_FILE_BYTES
        ):
            return None
        budget.files += 1
        limit = min(MAX_FILE_BYTES, MAX_SEARCH_BYTES - budget.bytes_read)
        if current.st_size > limit:
            budget.truncated = True
            return None
        with os.fdopen(child, "rb", closefd=False) as stream:
            raw = stream.read(limit + 1)
        budget.bytes_read += len(raw)
        if len(raw) > limit:
            budget.truncated = True
            return None
        if b"\x00" in raw or b"PRIVATE KEY-----" in raw:
            return None
        return raw.decode("utf-8")
    except (OSError, UnicodeError):
        return None
    finally:
        os.close(child)


def _preview(line: str, offset: int) -> str:
    if _SECRET_LINE.search(line):
        return "[potential credential redacted]"
    start = 0
    if offset >= MAX_PREVIEW:
        # A casefold character can represent multiple source characters.
        for start, char in enumerate(line):
            offset -= len(char.casefold())
            if offset < 0:
                break
        start = max(start - 36, 0)
    end = start + MAX_PREVIEW
    text = "".join(c if c.isprintable() else " " for c in line[start:end])
    return ("…" if start else "") + text + ("…" if len(line) > end else "")


def search_workspace(workspace: Path, *, path: str, query: str) -> dict:
    """Case-insensitive literal search over small UTF-8 project files."""
    if not isinstance(query, str) or not query.strip() or len(query) > 120 or not query.isprintable():
        raise ValueError("Search needs a single bounded literal query")
    root = _relative(path)
    needle = query.casefold()
    budget = _Budget()
    matches: list[dict[str, str | int]] = []
    with _directory(workspace, root) as (fd, device):
        walk = _walk(fd, root, device, budget, MAX_DEPTH, searching=True)
        try:
            for parent, name, item, directory in walk:
                if directory:
                    continue
                if item.suffix.casefold() not in _TEXT and name.casefold() not in _TEXT_NAMES:
                    continue
                if budget.files >= MAX_FILES or budget.bytes_read >= MAX_SEARCH_BYTES:
                    budget.truncated = True
                    break
                text = _read(parent, name, device, budget)
                if text is None:
                    continue
                for number, line in enumerate(text.splitlines(), 1):
                    offset = line.casefold().find(needle)
                    if offset < 0:
                        continue
                    if len(matches) >= MAX_RESULTS:
                        budget.truncated = True
                        break
                    matches.append({
                        "path": item.as_posix(), "line": number, "preview": _preview(line, offset),
                    })
                if len(matches) >= MAX_RESULTS:
                    budget.truncated = True
                    break
        finally:
            walk.close()
    return {
        "path": root.as_posix(), "matches": matches, "truncated": budget.truncated,
        "scanned_entries": budget.visited, "files_read": budget.files,
    }
