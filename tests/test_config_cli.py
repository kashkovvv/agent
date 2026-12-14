import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from agent import cli
from agent.config import CONFIG_DIR, build_agent, load_config
from agent.llm import FakeLLM
from agent.types import LLMResponse, Reply, Skill, Turn, Usage


def test_bare_and_prompt_only_configs_use_packaged_prompts(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    rules = CONFIG_DIR.parent / "skills" / "clarification" / "instruction.md"
    base = CONFIG_DIR.parent / "agent" / "prompts" / "base.md"
    llm = FakeLLM(["bare", "prompt_only"])

    assert build_agent("bare", llm).send("Задача") == "bare"
    assert build_agent("prompt_only", llm).send("Задача") == "prompt_only"
    assert llm.calls[0].messages[0]["content"] == base.read_text(encoding="utf-8").strip()
    assert llm.calls[1].messages[0]["content"].endswith(rules.read_text(encoding="utf-8").strip())
    assert all(call.tools is None for call in llm.calls)


def test_clarification_config_passes_options_to_the_team_skill(monkeypatch) -> None:
    class ClarificationSkill(Skill):
        name = "clarification"

        def before(self, turn: Turn) -> Reply:
            return Reply(f"{turn.user_text} ({self.options['max_questions']})?")

    module = ModuleType("skills.clarification.skill")
    module.__dict__["ClarificationSkill"] = ClarificationSkill
    monkeypatch.setitem(sys.modules, module.__name__, module)
    llm = FakeLLM([])
    agent = build_agent("clarification", llm)

    assert agent.skills[0].options == {
        "threshold": 8,
        "max_questions": 3,
        "max_total": 5,
        "confirm_summary": False,
    }
    assert agent.send("Нужны подробности") == "Нужны подробности (3)?"
    assert not llm.calls


def test_clarification_reports_its_missing_dependency(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "skills.clarification.skill", None)
    with pytest.raises(ValueError, match=r"clarification.*skills\.clarification\.skill"):
        build_agent("clarification", FakeLLM([]))


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ("skills: [{name: demo}]", "Unknown skill 'demo'"),
        ("skills: [{name: clarification, options: []}]", "Options for skill 'clarification'"),
        ("tools: [demo]", "Unknown tool 'demo'"),
        ("max_tool_calls: true", "max_tool_calls must be a positive integer"),
        ("model: provider/model", "Choose the model at launch"),
        ("skills: [", "Cannot load config"),
    ],
)
def test_invalid_configs_report_the_problem(tmp_path, extra, message) -> None:
    (tmp_path / "prompt.md").write_text("Prompt", encoding="utf-8")
    config = tmp_path / "custom.yaml"
    config.write_text(f"name: custom\nsystem_prompt: prompt.md\n{extra}\n", encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        build_agent(config, FakeLLM([]))


def test_config_accepts_relative_prompt_and_enables_only_requested_tools(tmp_path) -> None:
    (tmp_path / "prompt.md").write_text("Локальный промпт", encoding="utf-8")
    config = tmp_path / "custom.yaml"
    config.write_text(
        "name: custom\nsystem_prompt: prompt.md\ntools: [read_file]\nmax_tool_calls: 1\n",
        encoding="utf-8",
    )
    llm = FakeLLM(["Готово"])
    agent = build_agent(load_config(config), llm, workspace=tmp_path)
    assert agent.send("Привет") == "Готово"
    assert llm.calls[0].messages[0]["content"] == "Локальный промпт"
    tools = llm.calls[0].tools
    assert tools is not None
    assert [tool["function"]["name"] for tool in tools] == ["read_file"]


def test_cli_trace_shows_only_current_turn_and_respects_no_cache(tmp_path, monkeypatch, capsys):
    models = []
    llm = FakeLLM([LLMResponse("Первый", Usage(4, 2)), LLMResponse("Второй", Usage(8, 3))])

    def create_model(name):
        models.append(name)
        return llm

    monkeypatch.setattr(cli, "OpenAICompatLLM", create_model)
    messages = iter(["  ", "  Первый запрос", "Следующий запрос", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(messages))
    cache_dir = tmp_path / "cache"
    args = [
        "--model",
        "provider/model",
        "--config",
        "prompt_only",
        "--trace",
        "--no-cache",
        "--cache-dir",
        str(cache_dir),
    ]

    assert cli.main(args) == 0
    output = capsys.readouterr().out
    assert models == ["provider/model"]
    assert "Агент: Первый" in output and "Агент: Второй" in output
    assert output.count("[llm] provider/model") == 2
    totals = [line for line in output.splitlines() if line.startswith("Ход")]
    assert [line.rsplit(" ", 1)[-1] for line in totals] == ["4/2", "8/3"]
    assert llm.calls[0].messages[-1]["content"] == "  Первый запрос"
    assert not cache_dir.exists()


def test_cli_reuses_team_cache_across_sessions(tmp_path, monkeypatch, capsys) -> None:
    llm = FakeLLM([LLMResponse("Один ответ", Usage(15, 5))])
    monkeypatch.setattr(cli, "OpenAICompatLLM", lambda name: llm)
    args = ["--model", "provider/model", "--trace", "--cache-dir", str(tmp_path)]
    for _ in range(2):
        messages = iter(["Тот же запрос", "/exit"])
        monkeypatch.setattr("builtins.input", lambda prompt, messages=messages: next(messages))
        assert cli.main(args) == 0
    output = capsys.readouterr().out
    assert output.count("Агент: Один ответ") == 2
    assert "токены вход/выход 0/0" in output
    assert len(llm.calls) == 1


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
    monkeypatch.setattr(cli, "OpenAICompatLLM", lambda name: llm)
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


def test_cli_displays_model_error(monkeypatch, capsys, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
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
