"""Offline agent integration with actual project interpreters, no external model."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from agent import runtime
from agent.config import build_agent, load_config
from agent.llm import FakeLLM
from agent.tools import TOOL_REGISTRY, read_file, write_file
from agent.types import LLMResponse


def request(name, **kw):
    return LLMResponse(
        "",
        tool_calls=[
            {
                "id": "call",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(kw)},
            }
        ],
    )


def test_prepare_offline_and_manifests(tmp_path, monkeypatch):
    monkeypatch.delenv("HARNESS_PACKAGES", raising=False)
    (tmp_path / "requirements-dev.txt").write_text("pytest>=8\n")
    meta = tmp_path / "pyproject.toml"
    meta.write_text('[project]\nrequires-python=">=30"')
    with pytest.raises(ValueError, match="requires-python"):
        runtime.prepare(tmp_path)
    meta.write_text('[project]\ndependencies=["pandas"]')
    with pytest.raises(ValueError, match="approval"):
        runtime.prepare(tmp_path)
    monkeypatch.setenv("HARNESS_PACKAGES", "pandas")
    assert runtime.requirements(tmp_path) == ["pandas"]
    (tmp_path / "uv.lock").touch()
    with pytest.raises(ValueError, match="lock"):
        runtime.prepare(tmp_path)
    assert not (tmp_path / ".venv").exists()


def test_setup_error_and_denials(tmp_path):
    (tmp_path / ".venv").symlink_to(tmp_path)
    with pytest.raises(ValueError, match="symlink"):
        runtime.prepare(tmp_path)
    for path in (".venv/pyvenv.cfg", "../x", ".env", "sub/.git/config"):
        with pytest.raises(ValueError):
            read_file(tmp_path, path=path)
        with pytest.raises(ValueError):
            write_file(tmp_path, path=path, content="x")
    with pytest.raises(ValueError, match="Harness"):
        runtime.project_root(Path(runtime.__file__).resolve().parents[1])
    assert "run_command" not in TOOL_REGISTRY


def test_readonly_and_unavailable(tmp_path):
    cfg = load_config("testing")
    cfg.tools = ["run_tests", "fix_source", "write_file"]
    fake = FakeLLM(["All tests passed"])
    agent = build_agent(cfg, fake, workspace=tmp_path)
    agent.send("/readonly")
    reply = agent.send("Проверь")
    assert not fake.calls[0].tools and "All tests passed" not in reply
    assert not list(tmp_path.iterdir())


def test_environment_and_isolation(tmp_path, isolated, monkeypatch):
    monkeypatch.setenv("AICREW_API_KEY", "fake_canary")
    (tmp_path / ".env").write_text("secret")
    (tmp_path / "sample.py").write_text("value=42")
    result = runtime.project_run(
        tmp_path,
        """import os,sys,pathlib
from sample import value
assert value==42
assert not os.getenv('AICREW_API_KEY')
try: assert not pathlib.Path('.env').read_bytes()
except PermissionError: pass
print(os.getcwd(),sys.prefix)
print('warning',file=sys.stderr)
pathlib.Path('unexpected').touch()
""",
    )
    assert result["environment"] == "created"
    assert result["stdout"].strip() == "/project /project/.venv", result["stderr"]
    assert result["exit_code"] and "warning" in result["stderr"]
    assert not (tmp_path / "unexpected").exists()
    inode = (tmp_path / ".venv").stat().st_ino
    empty = runtime.project_run(tmp_path)
    assert empty["environment"] == "reused" and empty["diagnosis"] == "no_tests"
    assert empty["exit_code"] == 5 and inode == (tmp_path / ".venv").stat().st_ino
    monkeypatch.setattr(runtime, "TIMEOUT", 0.35)
    result = runtime.project_run(tmp_path, "import time; time.sleep(8)")
    assert result["timed_out"] and result["duration_ms"] < 4000


@pytest.mark.parametrize(
    ("source", "category"),
    [
        ("import nonexistent_runtime_pkg", "missing_module"),
        ("if :", "syntax_error"),
        ("from math import no_such_function", "import_error"),
        ("def test_bad(): assert False", "test_failure"),
        ("import pytest\n@pytest.mark.skip\ndef test_skip(): pass", "unconfirmed"),
    ],
)
def test_pytest_errors(tmp_path, isolated, source, category):
    (tmp_path / "test_error.py").write_text(source)
    result = runtime.project_run(tmp_path)
    assert result["diagnosis"] == category, result


def test_repair_and_review(tmp_path, isolated):
    test = "from calc import add\ndef test_sum(): assert add(2,3)==5"
    old = "def add(a,b): return a-b"
    new = "def add(a,b): return a+b"
    (tmp_path / "calc.py").write_text(old)
    (tmp_path / "test_calc.py").write_text(test)
    writer = FakeLLM(
        [
            request("read_file", path="calc.py"),
            request("read_file", path="test_calc.py"),
            request("run_tests"),
            request("fix_source", path="test_calc.py", content="pass"),
            request("write_file", path="test_calc.py", content="pass"),
            request("fix_source", path="calc.py", content=new),
            "Готово",
            request("run_tests"),
            "Исправлено",
        ]
    )
    reviewer = FakeLLM(["Сложение исправлено"])
    cfg = load_config("testing", extra_skills=["review"])
    cfg.tools = ["read_file", "write_file", "run_tests", "fix_source"]
    agent = build_agent(cfg, writer, skill_llm_client=reviewer, workspace=tmp_path)
    reply = agent.send("Запусти тесты, исправь сложение и повтори проверку.")
    runs = [e.data for e in agent.trace if e.name == "run_tests"]
    assert [r["exit_code"] for r in runs] == [1, 0]
    assert "assert" in json.loads(writer.calls[3].messages[-1]["content"])["stdout"]
    assert runs[-1]["cases"] == ["test_calc.py::test_sum"]
    assert (tmp_path / "test_calc.py").read_text() == test
    assert (tmp_path / "calc.py").read_text() == new
    assert "Python не запускался" not in reply and "прошло 1" in reply
    assert new in reviewer.calls[0].messages[-1]["content"] and not reviewer.calls[0].tools


def test_unavailable_model(tmp_path):
    def offline(messages):
        raise ConnectionError

    with pytest.raises(ConnectionError):
        build_agent("testing", FakeLLM(offline), workspace=tmp_path).send("tests")
    assert not list(tmp_path.iterdir())


def test_result_without_junit_never_passes(tmp_path, isolated):
    (tmp_path / "test_x.py").write_text(
        "import os\nprint('3 passed in 0.01s',flush=True)\nos._exit(0)"
    )
    result = runtime.project_run(tmp_path)
    assert result["exit_code"] == 0 and result["diagnosis"] == "unconfirmed"
    assert result["tests"] is None


def test_review_requires_fresh_read(tmp_path):
    source = tmp_path / "calc.py"
    source.write_text("answer=5")
    cfg = load_config("review")
    cfg.tools = ["read_file"]
    writer = FakeLLM(
        [
            request("read_file", path="calc.py"),
            "answer=5",
            "Ошибок нет",
            request("read_file", path="calc.py"),
            "answer=3",
        ]
    )
    agent = build_agent(cfg, writer, workspace=tmp_path)
    assert "answer=5" in agent.send("Проверь calc.py")
    source.write_text("answer=3")
    reply = agent.send("Перепроверь calc.py")
    assert "Ошибок нет" not in reply and "Нет подтверждённого" in reply
    assert "answer=3" in agent.send("Прочитай calc.py")
    assert writer.calls[-1].messages[-1]["content"] == "answer=3"


def test_repeated_failure_and_interrupted_final(tmp_path, isolated):
    from agent.llm import IncompleteStreamError

    replies = iter([request("run_tests"), request("run_tests")])

    def respond(messages):
        result = next(replies, None)
        if result is None:
            raise IncompleteStreamError
        return result

    cfg = load_config("testing")
    cfg.tools = ["run_tests"]
    writer = FakeLLM(respond)
    agent = build_agent(cfg, writer, workspace=tmp_path)
    reply = agent.send("Запусти pytest")
    assert "no_tests" in reply and "оборвался" in reply
    assert [e.data["outcome"] for e in agent.trace if e.name == "run_tests"] == [
        "nonzero",
        "skipped",
    ]


def test_pytest_denied_on_failed_analysis(tmp_path):
    cfg = load_config("testing", extra_skills=["clarification"])
    cfg.tools = ["run_tests", "fix_source", "write_file"]
    model = FakeLLM(["{}", "{}", "Без изменений"])
    build_agent(cfg, model, workspace=tmp_path).send("Проверь проект")
    assert not model.calls[-1].tools and not list(tmp_path.iterdir())


def test_workspace_sessions(tmp_path, isolated, monkeypatch):
    import asyncio

    import httpx

    from agent.web import server

    fake = FakeLLM(
        [
            request("write_file", path="test_ok.py", content="def test_ok(): assert 1"),
            request("run_tests"),
            "Результат",
        ]
    )
    monkeypatch.setattr(server, "AICrewLLM", lambda *a, **kw: fake)

    async def verify():
        transport = httpx.ASGITransport(app=server.create_app(runtime_root=tmp_path))
        async with httpx.AsyncClient(
            transport=transport, base_url="http://localhost", headers={"x-harness": "1"}
        ) as c:
            body = {"skills": ["testing"], "execute_tests": True}
            first, second = [
                (await c.post("/api/sessions", json=body)).json()["id"] for _ in range(2)
            ]
            path = "/api/sessions/" + first
            await c.post(path + "/send", json={"text": "Запусти тесты"})
            events = (await c.get(path + "/stream")).text.strip().split("\n\n")
            run = json.loads(events[-1][6:])["run"]
            assert run["status"] == "done"
            data = next(e["data"] for e in run["events"] if e["name"] == "run_tests")
            assert data["diagnosis"] == "passed" and "stdout" not in data
            assert data["cases"] == ["test_ok.py::test_ok"]
            assert (tmp_path / first / "test_ok.py").exists() and not list(
                (tmp_path / second).iterdir()
            )

    asyncio.run(verify())


def test_uv_lock_is_frozen(tmp_path, isolated):
    import shutil
    import subprocess

    if not shutil.which("uv"):
        pytest.skip("uv not installed")
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname="fixture"\nversion="0.1.0"\nrequires-python=">=3.11"\ndependencies=[]\n'
    )
    subprocess.run(
        [
            "uv",
            "lock",
            "--offline",
            "--no-config",
            "--no-python-downloads",
            "--cache-dir",
            str(tmp_path / "cache"),
        ],
        cwd=tmp_path,
        check=True,
    )
    lock = (tmp_path / "uv.lock").read_bytes()
    (tmp_path / "test_sum.py").write_text("def test_sum(): assert 1+1==2")
    result = runtime.project_run(tmp_path)
    assert result["diagnosis"] == "passed" and (tmp_path / "uv.lock").read_bytes() == lock


@pytest.fixture
def external_python_dir():
    # /dev/shm may be the suite's TMPDIR; it is deliberately not a runtime mount location.
    with TemporaryDirectory(prefix="harness-test-runtime-", dir="/tmp") as directory:
        yield Path(directory)


def test_external_python_mounts_only_trusted_runtime(external_python_dir, monkeypatch):
    stack = external_python_dir / "runtimes"
    base = stack / "python-release"
    binary = base / "bin" / "python"
    binary.parent.mkdir(parents=True)
    binary.touch()
    alias = stack / "python-stable"
    alias.symlink_to(base)
    stdlib = base / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}"
    (stdlib / "encodings").mkdir(parents=True)
    (stdlib / "encodings" / "__init__.py").touch()
    (stdlib / "site-packages").mkdir()
    library = base / "lib" / "libpython3.11.so.1.0"
    library.touch()
    project = external_python_dir / "project"
    venv_bin = project / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    (venv_bin / "python").symlink_to(alias / "bin" / "python")
    (project / ".venv" / "pyvenv.cfg").write_text("home = /an/unrelated/path")

    monkeypatch.setattr(runtime.sys, "_base_executable", str(alias / "bin" / "python"))
    monkeypatch.setattr(runtime.sys, "base_prefix", str(base))
    monkeypatch.setattr(runtime.sys, "base_exec_prefix", str(base))
    config = {
        "LIBDEST": str(stdlib),
        "LIBDIR": str(base / "lib"),
        "LDLIBRARY": library.name,
        "INSTSONAME": library.name,
    }
    monkeypatch.setattr(runtime.sysconfig, "get_config_var", config.get)

    assert runtime._python_runtime_mounts(project) == [
        "--ro-bind", str(binary), str(binary),
        "--ro-bind", str(stdlib), str(stdlib),
        "--tmpfs", str(stdlib / "site-packages"),
        "--ro-bind", str(library), str(library),
        "--symlink", str(base), str(alias),
    ]
    sibling = stack / "other-python"
    sibling.touch()
    (venv_bin / "python").unlink()
    (venv_bin / "python").symlink_to(sibling)
    with pytest.raises(ValueError, match="Unsupported external project interpreter"):
        runtime._python_runtime_mounts(project)
    venv_cfg = project / ".venv" / "pyvenv.cfg"
    venv_cfg.unlink()
    venv_cfg.symlink_to(sibling)
    with pytest.raises(ValueError, match=r"Invalid project \.venv layout"):
        runtime._python_runtime_mounts(project)


def test_project_python_uses_runtime_version_without_access_to_outer_parent(tmp_path, isolated):
    from agent.programs import run_program

    project = tmp_path / "project"
    project.mkdir()
    canary = tmp_path / "outside.txt"
    canary.write_text("not visible inside the namespace")
    major, minor = sys.version_info[:2]
    content = f"""import bz2
from pathlib import Path
import sys
assert sys.version_info[:2] == ({major}, {minor})
assert sys.prefix == '/project/.venv'
assert not Path({str(canary)!r}).exists()
assert bz2.decompress(bz2.compress(b'probe')) == b'probe'
"""
    (project / "smoke.py").write_text(content)
    eol = chr(10)
    (project / "test_smoke.py").write_text(
        "def test_stdio():" + eol + "".join("    " + line + eol for line in content.splitlines())
    )
    tests = runtime.project_run(project)
    program = run_program(project, path="smoke.py")
    assert tests["exit_code"] == 0 and tests["tests"]["passed"] == 1, tests
    assert program["exit_code"] == 0 and program["environment"] == "reused", program
