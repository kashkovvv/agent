"""Project Python on Linux. Only trusted setup runs outside the read-only namespace."""

import os
import re
import shutil
import sys
import sysconfig
import tomllib
import venv
import xml.etree.ElementTree as ET
from importlib.metadata import distribution
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from threading import Lock
from time import perf_counter

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name

from agent.execution import capture
from agent.progress import stage

_SETUP = Lock()
TIMEOUT = 120
ENV = {
    "PATH": "/usr/bin:/bin",
    "LANG": "C.UTF-8",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
}
PROTECTED = {".git", ".ssh", ".aws", ".venv", ".codex", ".agents", ".gnupg"}


def project_root(root: Path) -> None:
    harness = Path(__file__).resolve().parents[1]
    if (
        root == Path.home()
        or harness.is_relative_to(root)
        or (root.is_relative_to(harness) and not root.is_relative_to(harness / "workspace"))
    ):
        raise ValueError("Choose a separate project outside Harness or under workspace/")


def _manifest(root: Path, name: str) -> str:
    path = root / name
    if path.is_symlink():
        raise ValueError(f"Symlink forbidden: {name}")
    if not path.exists():
        return ""
    if not path.is_file() or path.stat().st_size > 65536:
        raise ValueError(f"Invalid manifest: {name}")
    return path.read_text(encoding="utf-8")


def _uv_export(root: Path) -> list[str]:
    """Read a frozen lock without running project hooks on the host."""
    uv = shutil.which("uv")
    if not uv or not _manifest(root, "uv.lock").strip():
        raise ValueError("Missing uv executable or empty uv.lock")
    sandbox = _sandbox(root)
    sandbox.extend(["--ro-bind", str(Path(uv).resolve()), "/uv"])
    report = isolated(
        root,
        [
            "/uv",
            "export",
            "--offline",
            "--no-config",
            "--no-python-downloads",
            "--no-build",
            "--frozen",
            "--no-emit-project",
            "--no-header",
            "--no-annotate",
            "--no-hashes",
            "--no-dev",
            "--cache-dir",
            "/tmp/cache",
        ],
        sandbox,
    )
    if report["exit_code"] or report["truncated"]:
        raise ValueError("Cannot export uv.lock offline. Supply a prepared .venv")
    return [line for line in report["stdout"].splitlines() if line.strip()]


def requirements(root: Path) -> list[str]:
    meta = tomllib.loads(_manifest(root, "pyproject.toml"))
    project = meta.get("project", {})
    locked = (root / "uv.lock").exists()
    if any((root / lock).exists() for lock in ("poetry.lock", "Pipfile.lock")) or (
        "poetry" in meta.get("tool", {}) or ("uv" in meta.get("tool", {}) and not locked)
    ):
        raise ValueError("Prepare .venv with the project's lock manager first (uv/Poetry)")
    if not SpecifierSet(project.get("requires-python", "")).contains(
        ".".join(map(str, sys.version_info[:3]))
    ):
        raise ValueError("Incompatible requires-python; supply a compatible .venv")
    items = _uv_export(root) if locked else list(project.get("dependencies", []))
    for name in ("requirements.txt", "requirements-dev.txt"):
        if locked and (root / name).exists():
            raise ValueError("Conflicting requirements and uv.lock. Supply a prepared .venv")
        for line in _manifest(root, name).splitlines():
            item = line.split("#")[0].strip()
            if item and item != "-r requirements.txt":
                items.append(item)
    allowed = {
        canonicalize_name(p.strip())
        for p in os.getenv("HARNESS_PACKAGES", "").split(",")
        if p.strip()
    }
    dependencies = []
    for item in items:
        req = Requirement(item)
        if req.url or req.extras:
            raise ValueError("URLs and extras require a preconfigured .venv")
        if req.marker and not req.marker.evaluate():
            continue
        name = canonicalize_name(req.name)
        if name == "pytest" and req.specifier.contains(distribution("pytest").version):
            continue
        if name not in allowed:
            raise ValueError(
                f"Dependency {name} requires operator approval via HARNESS_PACKAGES or an existing .venv"
            )
        dependencies.append(name + str(req.specifier))
    return dependencies


def _seed_pytest(site: Path) -> None:
    # Copy only installed runner distributions, never add Harness site-packages to sys.path.
    for package in ("pytest", "pluggy", "iniconfig", "pygments", "packaging"):
        dist = distribution(package)
        for file in dist.files or []:
            if file.is_absolute() or ".." in file.parts or "__pycache__" in file.parts:
                continue
            target = site / file
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(str(dist.locate_file(file))), target)


def prepare(root: Path) -> dict:
    start = perf_counter()
    setup = _prepare(root)
    setup["setup_ms"] = round((perf_counter() - start) * 1000)
    return setup


def _prepare(root: Path) -> dict:
    project_root(root.resolve())
    folder = root / ".venv"
    with _SETUP:
        if folder.is_symlink():
            raise ValueError("Invalid .venv symlink")
        if folder.exists():
            if not (folder / "pyvenv.cfg").is_file() or not (folder / "bin/python").is_file():
                raise ValueError("Invalid .venv; repair it manually")
            return {"environment": "reused"}
        deps = requirements(root)
        with TemporaryDirectory(dir=root, prefix=".setup-") as temp:
            path = Path(temp)
            venv.EnvBuilder(with_pip=False, symlinks=True).create(path)
            # Activation scripts embed the staging path even though Python uses pyvenv.cfg.
            for script in (path / "bin").glob("activate*"):
                script.write_bytes(
                    script.read_bytes().replace(os.fsencode(path), os.fsencode(folder))
                )
            site = (
                path / f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
            )
            if deps:
                stage("tool", "run_tests", "install")
                install = capture(
                    path,
                    [
                        sys.executable,
                        "-I",
                        "-m",
                        "pip",
                        "--isolated",
                        "--disable-pip-version-check",
                        "install",
                        "--no-cache-dir",
                        "--only-binary=:all:",
                        *(["--no-deps"] if (root / "uv.lock").exists() else []),
                        "--target",
                        str(site),
                        *deps,
                    ],
                    {**ENV, "PIP_CONFIG_FILE": os.devnull},
                    100,
                )
                if install["exit_code"] or install["timed_out"] or install["cancelled"]:
                    return {
                        **install,
                        "environment": "install_failed",
                        "outcome": "environment_error",
                        "command": "pip install (wheels)",
                        "dependencies": deps,
                    }
            if not (site / "pytest").exists():
                _seed_pytest(site)
            path.rename(folder)
        return {"environment": "created", "dependencies": deps}


def _sandbox(root: Path) -> list[str]:
    # Bind only the project and system runtime. Hide private directories, including nested ones.
    cmd = [
        "/usr/bin/bwrap",
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--ro-bind",
        "/usr",
        "/usr",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--size",
        "67108864",
        "--tmpfs",
        "/tmp",
        "--ro-bind",
        str(root),
        "/project",
        "--chdir",
        "/project",
    ]
    for part in ("lib", "lib64", "bin"):
        if Path("/", part).exists():
            cmd.extend(["--symlink", f"usr/{part}", f"/{part}"])
    for base, dirs, files in os.walk(root):
        for item in dirs.copy() + files:
            path = Path(base, item)
            if path == root / ".venv":
                dirs.remove(item)
            elif item in PROTECTED or item.startswith((".env", ".setup-")):
                if item in dirs:
                    dirs.remove(item)
                if not path.is_symlink():
                    dest = str("/project" / path.relative_to(root))
                    cmd.extend(
                        ["--tmpfs", dest] if path.is_dir() else ["--ro-bind", "/dev/null", dest]
                    )
    return cmd


def junit(data: bytes) -> dict[str, int] | None:
    """A normal stdout line, or exit 0 with no report, is never a green run."""
    if len(data) > 2**20 or b"<!" in data or b"\0" in data:
        return None
    try:
        cases = ET.fromstring(data.decode("utf-8")).findall(".//testcase")
    except (UnicodeError, ET.ParseError, ValueError, LookupError):
        return None
    failed = sum(case.find("failure") is not None for case in cases)
    errors = sum(case.find("error") is not None for case in cases)
    skipped = sum(case.find("skipped") is not None for case in cases)
    return {
        "total": len(cases),
        "passed": max(0, len(cases) - failed - errors - skipped),
        "failed": failed,
        "errors": errors,
        "skipped": skipped,
    }


def diagnose(result: dict) -> str:
    out = result["stdout"] + result["stderr"]
    code = result["exit_code"]
    if result.get("cancelled"):
        return "cancelled"
    if result["timed_out"]:
        return "timeout"
    if result["stderr"].startswith("bwrap:"):
        return "isolation_error"
    if "No module named pytest" in result["stderr"]:
        return "missing_pytest"
    if code == 5:
        return "no_tests"
    if code == 4:
        return "configuration_error"
    if code:
        for key, status in (
            ("SyntaxError", "syntax_error"),
            ("ModuleNotFoundError", "missing_module"),
            ("No module named", "missing_module"),
            ("ImportError", "import_error"),
        ):
            if key in out:
                return status
        return {1: "test_failure", 2: "collection_error", 3: "pytest_error"}.get(
            code, "process_error"
        )
    tests = result["tests"]
    if tests and tests["passed"] and not (tests["failed"] or tests["errors"]):
        return "passed" if tests["passed"] == tests["total"] else "partial"
    return "unconfirmed"


def _python_runtime_mounts(root: Path) -> list[str]:
    """Expose the current Harness Python, not locations named by project configuration."""
    venv_dir = root / ".venv"
    bin_dir = venv_dir / "bin"
    if any(p.is_symlink() for p in (venv_dir, bin_dir, venv_dir / "pyvenv.cfg")):
        raise ValueError("Invalid project .venv layout")
    executable = (bin_dir / "python").resolve(strict=True)
    # This interpreter is already in the sandbox. Never mount anything based on it.
    if executable.is_relative_to("/usr") or executable.is_relative_to(root):
        return []

    base = Path(sys.base_prefix).resolve(strict=True)
    raw = Path(sys._base_executable)  # type: ignore[attr-defined]  # Present in CPython
    trusted = raw.resolve(strict=True)
    if executable != trusted:
        raise ValueError("Unsupported external project interpreter; recreate .venv with Harness Python")
    alias = raw.parent.parent
    if (
        not raw.is_absolute()
        or ".." in raw.parts
        or trusted.parent != base / "bin"
        or raw.parent.name != "bin"
        or alias.resolve(strict=True) != base
        or Path(sys.base_exec_prefix).resolve(strict=True) != base
        or len(base.parts) < 3
        or any(base.is_relative_to(p) or alias.is_relative_to(p) for p in (
            "/project", "/proc", "/dev", "/sys", "/run", "/usr"
        ))
        or root.is_relative_to(base)
        or base.is_relative_to(root)
        or root.is_relative_to(alias)
        or alias.is_relative_to(root)
        or (alias != base and alias.parent.resolve(strict=True) != base.parent)
    ):
        raise ValueError("Unsupported Harness Python installation layout")

    def runtime_path(value: str | None) -> Path:
        if not value:
            raise ValueError("Harness Python runtime path unavailable")
        path = Path(value)
        if not path.is_absolute() or ".." in path.parts or not path.resolve().is_relative_to(base):
            raise ValueError("Harness Python runtime path must stay inside its installation")
        # Use canonical installation paths in the sandbox, even when Python reports an alias.
        if path.is_relative_to(alias):
            return base / path.relative_to(alias)
        if not path.is_relative_to(base):
            raise ValueError("Unexpected Harness Python runtime alias")
        return path

    stdlib = runtime_path(sysconfig.get_config_var("LIBDEST"))
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    if (
        stdlib.name != "python" + version
        or stdlib.resolve() != stdlib
        or not (stdlib / "encodings" / "__init__.py").is_file()
    ):
        raise ValueError("Unsupported Harness Python standard library layout")

    def bind(source: Path, dest: Path) -> list[str]:
        return ["--ro-bind", str(source), str(dest)]

    mounts = bind(trusted, trusted) + bind(stdlib, stdlib)
    if raw.name != trusted.name:
        mounts += bind(trusted, base / "bin" / raw.name)
    for name in ("site-packages", "dist-packages"):
        packages = stdlib / name
        if packages.is_symlink():
            raise ValueError("Unsupported symlink in Harness Python site directories")
        if packages.is_dir():
            mounts += ["--tmpfs", str(packages)]
        elif packages.exists():
            raise ValueError("Invalid Harness Python site directory")

    libdir = runtime_path(sysconfig.get_config_var("LIBDIR"))
    libraries = dict.fromkeys(sysconfig.get_config_var(k) for k in ("LDLIBRARY", "INSTSONAME"))
    for name in libraries:
        # The trusted executable may link against a libpython beside its stdlib.
        if not name or not re.fullmatch(r"libpython[\d.]+[a-z]*\.so(?:\.[\d.]+)?", name):
            continue
        lib = libdir / name
        if lib.exists():
            source = lib.resolve(strict=True)
            if not source.is_file() or not source.is_relative_to(base):
                raise ValueError("Invalid Harness Python shared library location")
            mounts += bind(source, lib)
    if alias != base:
        mounts += ["--symlink", str(base), str(alias)]
    return mounts


def isolated(root: Path, command: list[str], sandbox: list[str], *, python: bool = False) -> dict:
    env = {
        **ENV,
        "HOME": "/tmp",
        "GOCACHE": "/tmp/cache",
        "GOPROXY": "off",
        "CARGO_NET_OFFLINE": "true",
    }
    if python:
        sandbox = [*sandbox, *_python_runtime_mounts(root)]
        env.update(VIRTUAL_ENV="/project/.venv", PATH="/project/.venv/bin:" + ENV["PATH"])
    result = capture(
        root,
        [
            *sandbox,
            "--",
            "/usr/bin/prlimit",
            "--as=2147483648",
            f"--cpu={max(1, int(TIMEOUT))}",
            "--nproc=256",
            "--fsize=16777216",
            "--core=0",
            "--nofile=256",
            "--",
            *command,
        ],
        env,
        TIMEOUT,
    )
    result.update(working_directory="/project", command=" ".join(command), argv=command)
    return result


def project_run(root: Path, code: str | None = None) -> dict:
    root = root.resolve()
    project_root(root)
    if not os.access("/usr/bin/bwrap", os.X_OK) or not os.access("/usr/bin/prlimit", os.X_OK):
        raise RuntimeError("Linux bubblewrap and prlimit required; execution refused")
    stage("tool", "run_tests" if code is None else "run_python", "prepare")
    setup = prepare(root)
    if "exit_code" in setup:
        return setup
    binary = ".venv/bin/python"
    args = (
        [
            "-m",
            "pytest",
            "-v",
            "--tb=short",
            "-p",
            "no:cacheprovider",
            "--junitxml=/tmp/harness.xml",
        ]
        if code is None
        else ["-c", code]
    )
    command = [binary, "-B", "-s", "-u", *args]
    stage("tool", "run_tests" if code is None else "run_python", "execute")
    sandbox = _sandbox(root)
    with NamedTemporaryFile() as report:
        if code is None:
            sandbox.extend(["--bind", report.name, "/tmp/harness.xml"])
        result = isolated(root, command, sandbox, python=True)
        if code is None:
            result["tests"] = junit(report.read(2**20 + 1))
    result.update(
        setup,
        interpreter=binary,
        working_directory="/project",
        command=" ".join(command if code is None else command[:-1]),
    )
    if code is not None:
        result.pop("argv", None)
    if code is None:
        result["diagnosis"] = diagnose(result)
        result["cases"] = re.findall(
            r"^([^\n]+?::\S+) (?:PASSED|FAILED|ERROR|SKIPPED)\b", result["stdout"], re.MULTILINE
        )[:20]
    return result
