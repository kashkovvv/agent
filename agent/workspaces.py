"""Local settings belong to the operator. Browser paths are always child names."""

import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from agent.runtime import project_root


def settings_file() -> Path:
    return (
        Path(os.getenv("XDG_CONFIG_HOME", str(Path.home() / ".config")))
        / "agent-harness"
        / "workspace.json"
    )


def default_root() -> Path:
    config = settings_file()
    root = (
        Path(json.loads(config.read_text())["root"])
        if config.is_file()
        else Path.home() / "HarnessProjects"
    )
    project_root(root.resolve())
    return root.resolve()


def save_root(root: Path) -> None:
    root = root.expanduser().resolve()
    project_root(root)
    root.mkdir(exist_ok=True, parents=True, mode=0o700)
    file = settings_file()
    file.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with NamedTemporaryFile(mode="w", dir=file.parent, delete=False) as handle:
        json.dump({"root": str(root)}, handle)
    Path(handle.name).replace(file)


def project(root: Path, name: str, *, create: bool) -> Path:
    root = root.resolve()
    project_root(root)
    if not re.fullmatch(r"[\w][\w .-]{0,80}", name) or (root / name).is_symlink():
        raise ValueError("Недопустимое имя проекта")
    path = root / name
    if create:
        path.mkdir(mode=0o700, parents=True)
    if not path.is_dir() or path.resolve().parent != root:
        raise ValueError("Папка недоступна")
    return path


def access(mode: str) -> list[str]:
    from agent.tools import TOOL_REGISTRY

    permissions = {
        "none": set(),
        "read": {"read"},
        "write": {"read", "write"},
        "execute": {"read", "write", "execute", "repair"},
    }
    return [k for k, t in TOOL_REGISTRY.items() if t.risk in permissions[mode]]


BROWSER_TOOLS = ("browser_targets", "browser_read", "browser_screenshot")
BROWSER_CONFIRMATIONS = frozenset(BROWSER_TOOLS[1:])


def browser_access(*, screenshot: bool) -> list[str]:
    """The browser is independent of ordinary workspace permissions."""
    return list(BROWSER_TOOLS if screenshot else BROWSER_TOOLS[:2])
