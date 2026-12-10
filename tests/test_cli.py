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
