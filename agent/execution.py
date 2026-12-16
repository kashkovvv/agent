"""Bounded capture for explicitly enabled, trusted local Python execution."""

import os
import re
import signal
import subprocess
import sys
from io import BufferedReader
from pathlib import Path
from threading import Thread
from time import monotonic
from uuid import uuid4

from agent.progress import stopped

OUTPUT_LIMIT = 8192


def test_summary(output: str) -> dict[str, int] | None:
    """Recognize final framework summaries only. Arbitrary output is not proof."""
    lines = output.strip().splitlines()
    if not lines:
        return None
    last = lines[-1].strip("= ")
    pytest = re.fullmatch(r"(.+) in [\d.]+s(?: \(.+\))?", last)
    if pytest:
        counts = {
            "error" if k == "errors" else k: int(n)
            for n, k in re.findall(
                r"(\d+) (passed|failed|errors?|skipped|xfailed|xpassed)\b", pytest[1]
            )
        }
        if counts:
            return {
                "total": sum(counts.values()),
                "passed": counts.get("passed", 0),
                "failed": counts.get("failed", 0),
                "errors": counts.get("error", 0),
            }
    ran = re.search(r"Ran (\d+) tests? in [\d.]+s\s+(OK|FAILED)(?: \((.*)\))?\s*\Z", output)
    if ran:
        total = int(ran[1])
        excluded = {k.strip(): int(n) for k, n in re.findall(r"([a-zA-Z ]+)=(\d+)", ran[3] or "")}
        return {
            "total": total,
            "passed": max(0, total - sum(excluded.values())),
            "failed": excluded.get("failures", 0),
            "errors": excluded.get("errors", 0),
        }
    return None


def _capture(pipe: BufferedReader, buffer: bytearray) -> None:
    with pipe:
        while chunk := pipe.read1(8192):
            buffer.extend(chunk)
            del buffer[: -OUTPUT_LIMIT - 1]


def execute(workspace: Path, code: str, timeout: float) -> dict:
    if not isinstance(code, str):
        raise TypeError("code must be a string")
    env = {k: os.environ[k] for k in ("SystemRoot",) if k in os.environ}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    command = [sys.executable, "-X", "utf8", "-s", "-u", "-c"]
    if sys.platform == "linux":
        # Set limits in the child, avoiding preexec_fn in threaded applications.
        command.extend(
            [
                """import sys, resource
for kind, cap in ((resource.RLIMIT_AS, 1024**3), (resource.RLIMIT_FSIZE, 16*1024**2),
                  (resource.RLIMIT_CPU, 10), (resource.RLIMIT_CORE, 0)):
    current, maximum = resource.getrlimit(kind)
    limit = min(value for value in (current, maximum, cap) if value != resource.RLIM_INFINITY)
    resource.setrlimit(kind, (limit, limit))
exec(compile(sys.argv.pop(1), '<string>', 'exec'))
""",
                code,
            ]
        )
    else:
        command.append(code)
    return capture(workspace, command, env, timeout)


def capture(workspace: Path, command: list[str], env: dict[str, str], timeout: float) -> dict:
    started = monotonic()
    proc = subprocess.Popen(
        command,
        cwd=workspace,
        env=env,
        start_new_session=os.name == "posix",
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    streams = {"stdout": bytearray(), "stderr": bytearray()}
    threads = []
    for name, buffer in streams.items():
        thread = Thread(target=_capture, args=(getattr(proc, name), buffer), daemon=True)
        thread.start()
        threads.append(thread)
    timed_out = cancelled = False
    try:
        while proc.poll() is None:
            if stopped():
                cancelled = True
                break
            if monotonic() - started >= timeout:
                timed_out = True
                break
            try:
                proc.wait(min(0.08, timeout))
            except subprocess.TimeoutExpired:
                continue
    finally:
        if os.name == "posix":
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        elif proc.poll() is None:
            proc.kill()
        proc.wait()
        for thread in threads:
            thread.join(0.5)
    text = {k: bytes(v[-OUTPUT_LIMIT:]).decode("utf-8", "replace") for k, v in streams.items()}
    truncated = any(len(v) > OUTPUT_LIMIT for v in streams.values()) or any(
        t.is_alive() for t in threads
    )
    tests = None if timed_out else test_summary(text["stderr"]) or test_summary(text["stdout"])
    outcome = "timeout" if timed_out else "nonzero" if proc.returncode else "completed"
    return dict(
        **text,
        execution_id=uuid4().hex,
        cancelled=cancelled,
        timed_out=timed_out,
        duration_ms=round((monotonic() - started) * 1000),
        exit_code=proc.returncode,
        outcome="cancelled" if cancelled else outcome,
        truncated=truncated,
        tests=tests,
    )
