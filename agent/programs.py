"""Small trusted argv adapters. No project command runs on the host."""

import json
import re
import shutil
from collections.abc import Callable
from pathlib import Path

from agent.progress import stage
from agent.runtime import ENV, _sandbox, isolated, prepare, project_root

Plan = list[list[str]]


def python_plan(root: Path, file: str) -> Plan:
    source = Path(file)
    interpreter = [".venv/bin/python", "-B", "-s"]
    # Preserve package context for relative imports without modifying sys.path.
    parts = source.with_suffix("").parts
    if (
        len(parts) > 1
        and all(part.isidentifier() for part in parts)
        and all(
            (root / folder / "__init__.py").is_file()
            for folder in source.parents
            if folder != Path(".")
        )
    ):
        return [[*interpreter, "-m", ".".join(parts)]]
    return [[*interpreter, file]]


def native(root: Path, file: str) -> Plan:
    compiler = "gcc" if file.endswith(".c") else "g++"
    return [[compiler, file, "-o", "/tmp/program"], ["/tmp/program"]]


def package(root: Path, file: str) -> Plan:
    data = json.loads((root / file).read_text())
    pm = data.get("packageManager", "").split("@")[0]
    locks = [
        name
        for lock, name in (
            ("pnpm-lock.yaml", "pnpm"),
            ("yarn.lock", "yarn"),
            ("package-lock.json", "npm"),
        )
        if (root / lock).is_file()
    ]
    if len(locks) > 1 or (pm and locks and pm not in locks):
        raise ValueError("Incompatible package manager locks")
    pm = pm or (locks[0] if locks else "npm")
    if pm not in {"npm", "pnpm", "yarn"} or not data.get("scripts", {}).get("test"):
        raise ValueError("Unsupported package manager or no test script")
    return [[pm, "test"]]


def node(root: Path, file: str) -> Plan:
    flags = []
    if file.endswith(".ts"):
        return [
            [
                "node",
                "/ts/tsc.js",
                file,
                "--target",
                "es2022",
                "--module",
                "commonjs",
                "--skipLibCheck",
                "--rootDir",
                ".",
                "--outDir",
                "/tmp/out",
            ],
            ["node", "/tmp/out/" + str(Path(file).with_suffix(".js"))],
        ]
    if re.search(r"(?:[._/]test[./]|\.spec\.)", file):
        flags.append("--test")
    return [["node", *flags, file]]


def java(root: Path, file: str) -> Plan:
    binary = Path("/usr/bin/java").resolve()
    if not binary.is_relative_to("/usr"):
        raise ValueError("Unsupported JDK location")
    return [
        [
            str(binary),
            "-Xmx128m",
            "-XX:ActiveProcessorCount=2",
            "-XX:CompressedClassSpaceSize=64m",
            "-XX:ReservedCodeCacheSize=64m",
            file,
        ]
    ]


ADAPTERS: dict[str, Callable[[Path, str], Plan]] = {
    ".py": python_plan,
    ".c": native,
    ".cpp": native,
    ".cc": native,
    ".cxx": native,
    ".js": node,
    ".mjs": node,
    ".cjs": node,
    ".ts": node,
    ".java": java,
    "package.json": package,
    "CMakeLists.txt": lambda r, f: [
        ["cmake", "-S", ".", "-B", "/tmp/build"],
        ["cmake", "--build", "/tmp/build"],
        ["ctest", "--test-dir", "/tmp/build", "--no-tests=error", "--output-on-failure"],
    ],
    "go.mod": lambda r, f: [["go", "test", "./..."]],
    "Cargo.toml": lambda r, f: [
        ["cargo", "test", "--offline", "--locked", "--target-dir", "/tmp/target"]
    ],
}


def available() -> list[str]:
    return [
        t
        for t in (
            "gcc",
            "g++",
            "node",
            "npm",
            "java",
            "javac",
            "go",
            "cargo",
            "rustc",
            "cmake",
            "ctest",
            "pnpm",
            "yarn",
        )
        if shutil.which(t, path=ENV["PATH"])
    ]


def run_program(workspace: Path, *, path: str) -> dict:
    from agent.tools import _workspace_path

    root = workspace.resolve()
    project_root(root)
    target = _workspace_path(root, path)
    if not target.is_file() or target.stat().st_size > 1048576:
        raise ValueError("Missing or oversized source/manifest")
    name = target.relative_to(root).as_posix()
    adapter = ADAPTERS.get(name) or ADAPTERS.get(target.suffix)
    if not adapter:
        raise ValueError("Unsupported file. Available binaries: " + ", ".join(available()))
    python = target.suffix == ".py"
    setup = prepare(root) if python else {}
    if "exit_code" in setup:
        return setup
    plan = adapter(root, "./" + name)
    sandbox = _sandbox(root)
    if target.suffix == ".ts":
        compiler = Path(__file__).resolve().parents[1] / "web/node_modules/typescript/lib"
        if not (compiler / "tsc.js").exists():
            raise ValueError("TypeScript compiler unavailable. Run npm --prefix web ci")
        sandbox.extend(["--ro-bind", str(compiler), "/ts"])
    if adapter is java:
        for folder in Path("/etc").glob("java-*-openjdk"):
            sandbox.extend(["--ro-bind", str(folder), str(folder)])
    # Keep compiler and binary inside one disposable mount namespace.
    for cmd in plan:
        if (
            not python
            and not shutil.which(cmd[0], path=ENV["PATH"])
            and not cmd[0].startswith("/tmp/")
        ):
            raise ValueError("Unavailable toolchain: " + cmd[0])
    stage("tool", "run_program", "execute")
    driver = """import subprocess,sys,json
plan=json.loads(sys.argv[1])
for i,cmd in enumerate(plan):
    p=subprocess.run(cmd)
    if p.returncode:
        if i<len(plan)-1: print('HARNESS_BUILD_FAILED',file=sys.stderr)
        sys.exit(p.returncode)
"""
    command = (
        plan[0] if len(plan) == 1 else ["/usr/bin/python3", "-I", "-c", driver, json.dumps(plan)]
    )
    result = isolated(root, command, sandbox, python=python)
    diagnosis = result["outcome"]
    if "HARNESS_BUILD_FAILED" in result["stderr"]:
        diagnosis = "compile_error"
    elif "SyntaxError" in result["stderr"]:
        diagnosis = "syntax_error"
    elif "No module named" in result["stderr"] or "MODULE_NOT_FOUND" in result["stderr"]:
        diagnosis = "missing_module"
    elif result["stderr"].startswith("bwrap:"):
        diagnosis = "isolation_error"
    tests = None
    if "--test" in plan[0] or adapter is package:
        counts = {
            k: int(v)
            for k, v in re.findall(r"(?m)^[#ℹ] (tests|pass|fail|skipped) (\d+)", result["stdout"])
        }
        if {"tests", "pass", "fail"} <= counts.keys():
            tests = {
                "total": counts["tests"],
                "passed": counts["pass"],
                "failed": counts["fail"],
                "errors": 0,
                "skipped": counts.get("skipped", 0),
            }
    elif plan[-1][0] == "ctest":
        summary = re.search(r"(\d+) tests failed out of (\d+)", result["stdout"])
        if summary:
            failures, total = map(int, summary.groups())
            tests = {
                "total": total,
                "passed": total - failures,
                "failed": failures,
                "errors": 0,
                "skipped": 0,
            }
    elif python and re.search(r"Ran \d+ tests? in", result["stderr"]):
        tests = result["tests"]
        if tests:
            tests["skipped"] = tests["total"] - tests["passed"] - tests["failed"] - tests["errors"]
    if tests and diagnosis == "completed":
        diagnosis = (
            "passed" if tests["passed"] and not (tests["failed"] or tests["errors"]) else "no_tests"
        )
    result.update(
        setup,
        command=" → ".join(" ".join(cmd) for cmd in plan),
        argv=plan,
        interpreter=plan[0][0],
        diagnosis=diagnosis,
        tests=tests,
    )
    return result
