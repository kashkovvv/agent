"""Local tools and the bounded Chat Completions tool loop."""

import json
import os
import subprocess
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from .types import Event, Message, ToolLLMClient

DEFAULT_MAX_TOOL_CALLS = 4
PYTHON_TIMEOUT = 10
TOOL_LIMIT_REPLY = "Достигнут лимит вызовов инструментов для этого хода."


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict
    run: Callable[..., str]

    def definition(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def _workspace_path(workspace: Path, path: str) -> Path:
    relative = Path(path)
    if relative.is_absolute():
        raise ValueError("Use a relative workspace path")
    target = (workspace / relative).resolve()
    if not target.is_relative_to(workspace):
        raise ValueError("Path is outside the workspace")
    return target


def read_file(workspace: Path, *, path: str) -> str:
    return _workspace_path(workspace, path).read_text(encoding="utf-8")


def write_file(workspace: Path, *, path: str, content: str) -> str:
    if not isinstance(content, str):
        raise TypeError("content must be a string")
    target = _workspace_path(workspace, path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"Wrote {target.relative_to(workspace)}"


def run_python(workspace: Path, *, code: str) -> str:
    if not isinstance(code, str):
        raise TypeError("code must be a string")
    # Keep parent environment variables, including API credentials, out of the child.
    env = {name: os.environ[name] for name in ("SystemRoot",) if name in os.environ}
    try:
        result = subprocess.run(
            [sys.executable, "-X", "utf8", "-s", "-c", code],
            cwd=workspace,
            check=False,
            env=env,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=PYTHON_TIMEOUT,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"Python execution timed out after {PYTHON_TIMEOUT}s") from exc

    output = (
        f"Exit code: {result.returncode}\n"
        f"stdout:\n{result.stdout[:8000]}\nstderr:\n{result.stderr[:8000]}"
    )
    if result.returncode:
        raise RuntimeError(output)
    return output


def _string_parameters(*names: str) -> dict:
    return {
        "type": "object",
        "properties": {name: {"type": "string"} for name in names},
        "required": list(names),
        "additionalProperties": False,
    }


TOOL_REGISTRY = {
    "read_file": Tool(
        "read_file", "Read a UTF-8 file in the workspace.", _string_parameters("path"), read_file
    ),
    "write_file": Tool(
        "write_file",
        "Create or replace a UTF-8 file in the workspace.",
        _string_parameters("path", "content"),
        write_file,
    ),
    "run_python": Tool(
        "run_python", "Run Python code in the workspace.", _string_parameters("code"), run_python
    ),
}


class ToolRunner:
    def __init__(self, tools: Iterable[Tool], workspace: Path, max_calls: int) -> None:
        if type(max_calls) is not int or max_calls < 1:
            raise ValueError("max_tool_calls must be a positive integer")
        self.tools = {tool.name: tool for tool in tools}
        self.workspace = workspace.resolve()
        if not self.workspace.is_dir():
            raise ValueError(f"Tool workspace is not a directory: {self.workspace}")
        self.max_calls = max_calls
        self.definitions = [tool.definition() for tool in self.tools.values()]

    def complete(self, llm: ToolLLMClient, messages: list[Message], trace: list[Event]) -> str:
        remaining = self.max_calls
        while True:
            response = llm.complete(
                messages.copy(),
                tools=self.definitions,
                tool_choice="none" if remaining == 0 else None,
            )
            if not response.tool_calls:
                return response.text
            if remaining == 0:
                trace.append(Event(kind="tool", name="limit", data={"error": TOOL_LIMIT_REPLY}))
                return TOOL_LIMIT_REPLY

            request = {
                "role": "assistant",
                "content": response.text or None,
                "tool_calls": response.tool_calls,
            }
            if response.reasoning_details:
                request["reasoning_details"] = response.reasoning_details
            messages.append(request)
            for call in response.tool_calls:
                if remaining > 0:
                    result = self._run(call, trace)
                    remaining -= 1
                else:
                    result = TOOL_LIMIT_REPLY
                    trace.append(
                        Event(
                            kind="tool", name="limit", data={"error": result, "call_id": call["id"]}
                        )
                    )
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})

    def _run(self, call: dict, trace: list[Event]) -> str:
        function = call["function"]
        name = function["name"]
        started = perf_counter()
        data = {"call_id": call["id"]}
        try:
            tool = self.tools.get(name)
            if tool is None:
                raise ValueError(f"Unknown or disabled tool: {name}")
            arguments = json.loads(function["arguments"])
            if not isinstance(arguments, dict):
                raise TypeError("Tool arguments must be a JSON object")
            return tool.run(self.workspace, **arguments)
        except Exception as exc:  # noqa: BLE001 - Report plugin failures to the model.
            data["error"] = str(exc)
            return f"Tool error: {exc}"
        finally:
            trace.append(
                Event(
                    kind="tool", name=name, data=data, ms=round((perf_counter() - started) * 1000)
                )
            )
