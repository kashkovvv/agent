import subprocess
import sys
from pathlib import Path

import pytest

from agent import cli
from agent.llm import FakeLLM
from agent.types import LLMResponse, Usage


def test_cli_traces_each_turn_and_replays_cached_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = FakeLLM([LLMResponse("Ответ 1", Usage(7, 2)), LLMResponse("Ответ 2", Usage(9, 3))])
    monkeypatch.setattr(cli, "OpenAICompatLLM", lambda *, model_name: fake)
    argv = [
        "--config",
        "prompt_only",
        "--model",
        "test/model",
        "--trace",
        "--cache-dir",
        str(tmp_path),
    ]

    for run in range(2):
        answers = iter(["", "Запрос 1", "Запрос 2", "/exit"])
        monkeypatch.setattr("builtins.input", lambda _, answers=answers: next(answers))
        assert cli.main(argv) == 0
        output = capsys.readouterr().out
        assert output.count("[llm_client]") == 2
        assert output.count("Ход:") == 2
        assert "Агент: Ответ 1" in output and "Агент: Ответ 2" in output
        assert ("7/2" in output and "9/3" in output) if run == 0 else output.count("0/0") == 4

    assert len(fake.calls) == 2
    assert fake.calls[0].messages[0]["content"] == cli.load_config("prompt_only").system_prompt
    assert fake.calls[1].messages[-2]["content"] == "Ответ 1"


def test_cli_no_cache_and_eof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = FakeLLM([LLMResponse("Ответ", Usage())])
    monkeypatch.setattr(cli, "OpenAICompatLLM", lambda *, model_name: fake)

    def read(prompt: str) -> str:
        if fake.calls:
            raise EOFError
        return "Вопрос"

    monkeypatch.setattr("builtins.input", read)
    assert cli.main(["--model", "test/model", "--no-cache", "--cache-dir", str(tmp_path)]) == 0
    assert not list(tmp_path.iterdir())
    assert "Ход:" not in capsys.readouterr().out


def test_cli_reports_config_error_before_creating_client(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = tmp_path / "wrong.yaml"
    config.write_text("model: test/model\n", encoding="utf-8")

    assert cli.main(["--model", "test/model", "--config", str(config)]) == 1
    assert "Укажи модель при запуске" in capsys.readouterr().err


def test_cli_enables_configured_tool_in_explicit_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "notes.txt").write_text("Содержимое", encoding="utf-8")
    (tmp_path / "base.md").write_text("Помогай писать код.", encoding="utf-8")
    config = tmp_path / "tools.yaml"
    config.write_text(
        "name: demo\nsystem_prompt: base.md\ntools: [read_file]\nmax_tool_calls: 1\n",
        encoding="utf-8",
    )
    read_file = {
        "id": "read-1",
        "type": "function",
        "function": {"name": "read_file", "arguments": '{"path": "notes.txt"}'},
    }
    fake = FakeLLM([LLMResponse("", Usage(), [read_file]), LLMResponse("Прочитал", Usage())])
    monkeypatch.setattr(cli, "OpenAICompatLLM", lambda *, model_name: fake)
    answers = iter(["Прочитай файл", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    args = ["--model", "test/model", "--config", str(config), "--workspace", str(workspace)]

    assert cli.main([*args, "--trace", "--no-cache"]) == 0
    assert fake.calls[1].messages[-1]["content"] == "Содержимое"
    assert fake.calls[1].tool_choice == "none"
    assert "[tool] read_file | ok" in capsys.readouterr().out


def test_cli_runs_configured_tool_through_tracing_and_cache(tmp_path, monkeypatch, capsys) -> None:
    (tmp_path / "prompt.md").write_text("Prompt", encoding="utf-8")
    (tmp_path / "note.txt").write_text("Содержимое", encoding="utf-8")
    config = tmp_path / "custom.yaml"
    config.write_text(
        "name: custom\nsystem_prompt: prompt.md\ntools: [read_file]\nmax_tool_calls: 1\n",
        encoding="utf-8",
    )
    request = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "read_file", "arguments": '{"path":"note.txt"}'},
    }
    llm = FakeLLM([LLMResponse("", Usage(5, 1), [request]), LLMResponse("Готово", Usage(9, 2))])
    monkeypatch.setattr(cli, "OpenAICompatLLM", lambda *, model_name: llm)
    messages = iter(["Прочитай файл", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(messages))
    cache_dir = tmp_path / "cache"

    assert (
        cli.main(
            [
                "--model",
                "provider/model",
                "--config",
                str(config),
                "--workspace",
                str(tmp_path),
                "--cache-dir",
                str(cache_dir),
                "--trace",
            ]
        )
        == 0
    )
    output = capsys.readouterr().out
    assert "[tool] read_file" in output
    assert "токены вход/выход 14/3" in output
    assert llm.calls[1].tool_choice == "none"
    assert llm.calls[1].messages[-1]["content"] == "Содержимое"
    assert len(list(cache_dir.glob("*.json"))) == 2


def test_cli_displays_model_error(monkeypatch, capsys) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert cli.main(["--model", "provider/model"]) == 1
    assert "OPENROUTER_API_KEY" in capsys.readouterr().err


def test_module_cli_help_works_without_a_key(monkeypatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    result = subprocess.run(
        [sys.executable, "-m", "agent", "--help"],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0
    assert "--model" in result.stdout and "--trace" in result.stdout
