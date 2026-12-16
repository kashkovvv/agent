import json
import subprocess
import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    DefaultHttpxClient,
    RateLimitError,
)

from agent import cli
from agent.config import SKILL_REGISTRY
from agent.llm import FakeLLM
from agent.types import Continue, LLMResponse, Skill, Turn, Usage
from evals.cache import CachedLLM
from skills.clarification.analyze import SCHEMA


def test_cli_traces_each_turn_and_replays_cached_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = FakeLLM([LLMResponse("Ответ 1", Usage(7, 2)), LLMResponse("Ответ 2", Usage(9, 3))])
    monkeypatch.setattr(cli, "OpenAICompatLLM", lambda *, model_name, timeout: fake)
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
    monkeypatch.setattr(cli, "OpenAICompatLLM", lambda *, model_name, timeout: fake)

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


@pytest.mark.parametrize("from_cli", [True, False])
def test_cli_enables_configured_tool_in_explicit_workspace(
    from_cli: bool,
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "notes.txt").write_text("Содержимое", encoding="utf-8")
    (tmp_path / "base.md").write_text("Помогай писать код.", encoding="utf-8")
    config = tmp_path / "tools.yaml"
    tools = "[]" if from_cli else "[read_file]"
    config.write_text(
        f"name: demo\nsystem_prompt: base.md\ntools: {tools}\nmax_tool_calls: 1\n",
        encoding="utf-8",
    )
    read_file = {
        "id": "read-1",
        "type": "function",
        "function": {"name": "read_file", "arguments": '{"path": "notes.txt"}'},
    }
    fake = FakeLLM([LLMResponse("", Usage(), [read_file]), LLMResponse("Прочитал", Usage())])
    monkeypatch.setattr(cli, "OpenAICompatLLM", lambda *, model_name, timeout: fake)
    answers = iter(["Прочитай файл", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    args = ["--model", "test/model", "--config", str(config), "--workspace", str(workspace)]

    if from_cli:
        args.append("--tool=read_file")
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
    monkeypatch.setattr(cli, "OpenAICompatLLM", lambda *, model_name, timeout: llm)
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


def _config_file(tmp_path: Path, settings: str) -> Path:
    (tmp_path / "prompt.md").write_text("Prompt", encoding="utf-8")
    config = tmp_path / "demo.yaml"
    config.write_text(f"name: demo\nsystem_prompt: prompt.md\n{settings}\n", encoding="utf-8")
    return config


def test_check_config_without_api(monkeypatch, capsys, tmp_path) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("AICREW_API_KEY", raising=False)
    sdk = Mock(side_effect=AssertionError("SDK should not be initialized"))
    monkeypatch.setattr("agent.llm.OpenAI", sdk)

    assert cli.main(["--check-config", "--config", "clarification"]) == 0
    output = capsys.readouterr().out
    assert "Вариант: clarification" in output
    assert "Скилы: clarification" in output
    assert "Инструменты: нет" in output

    config = _config_file(tmp_path, "tools: [read_file]\nmax_tool_calls: 2")
    args = ["--check-config", "--config", str(config), "--workspace", str(tmp_path)]
    assert cli.main(args) == 0
    output = capsys.readouterr().out
    assert "Инструменты: read_file" in output
    assert f"Рабочая папка: {tmp_path.resolve()}" in output
    assert "Лимит вызовов на ход: 2" in output

    assert cli.main([*args, "--workspace", str(config)]) == 1
    assert "workspace is not a directory" in capsys.readouterr().err
    sdk.assert_not_called()


@pytest.mark.parametrize(
    ("settings", "error"),
    [
        ("skills: [{name: missing}]", "Неизвестный скил"),
        ("tools: [missing]", "Неизвестный инструмент"),
        ("provider: aicrew", "через --provider"),
    ],
)
def test_check_config_rejects_invalid_settings(tmp_path, capsys, settings, error) -> None:
    config = _config_file(tmp_path, settings)
    assert cli.main(["--check-config", "--config", str(config)]) == 1
    assert error in capsys.readouterr().err


def test_normal_dialogue_requires_model() -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main([])
    assert exc.value.code == 2


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "wrong"])
def test_timeout_must_be_positive_and_finite(value: str) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["--check-config", "--timeout", value])
    assert exc.value.code == 2


def test_cli_saves_successful_and_failed_turns(tmp_path, monkeypatch, capsys) -> None:
    class TestSkill(Skill):
        name = "test_skill"

        def before(self, turn: Turn) -> Continue:
            return Continue()

    monkeypatch.setitem(SKILL_REGISTRY, TestSkill.name, TestSkill)
    config = _config_file(tmp_path, "skills: [{name: test_skill}]\ntools: [read_file]")
    read_file = {
        "id": "secret-api-call-id",
        "type": "function",
        "function": {"name": "read_file", "arguments": '{"path":"private-tool-argument"}'},
    }
    replies = iter(
        [LLMResponse("private-reply", Usage(3, 5)), LLMResponse("", Usage(2, 1), [read_file])]
    )

    def respond(messages):
        try:
            return next(replies)
        except StopIteration:
            raise RuntimeError("Authorization: Bearer sk-test-secret, raw API response") from None

    fake = FakeLLM(respond)
    monkeypatch.setattr(cli, "OpenAICompatLLM", lambda **kwargs: fake)
    inputs = iter(["", "private-user", "another-user"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    trace = tmp_path / "trace.jsonl"

    assert (
        cli.main(
            [
                "--model",
                "test/model",
                "--config",
                str(config),
                "--trace",
                "--trace-file",
                str(trace),
                "--no-cache",
            ]
        )
        == 1
    )
    output = capsys.readouterr()
    assert "Агент: private-reply" in output.out
    assert output.out.count("Ход:") == 2
    assert "Ошибка" in output.err

    contents = trace.read_text(encoding="utf-8")
    for private in (
        "private-user",
        "another-user",
        "private-reply",
        "Authorization",
        "sk-test-secret",
        "raw API response",
        "secret-api-call-id",
        "private-tool-argument",
    ):
        assert private not in contents
    first, second = map(json.loads, contents.splitlines())
    assert [(row["turn"], row["status"]) for row in (first, second)] == [(1, "ok"), (2, "error")]
    assert first["provider"] == "openrouter" and first["model"] == "test/model"
    assert first["config"] == "demo" and first["ms"] >= 0
    assert first["usage"] == {"input_tokens": 3, "output_tokens": 5}
    assert [(event["kind"], event["status"]) for event in second["events"]] == [
        ("skill", "ok"),
        ("llm_client", "ok"),
        ("tool", "error"),
        ("llm_client", "error"),
    ]
    assert second["events"][0]["data"] == {"hook": "before", "decision": "continue"}
    assert second["events"][2]["name"] == "read_file"
    assert second["events"][1]["usage"] == {"input_tokens": 2, "output_tokens": 1}
    assert second["usage"] is None


def test_cli_rejects_unwritable_trace_before_model_request(tmp_path, monkeypatch, capsys) -> None:
    model = Mock(spec=FakeLLM)
    monkeypatch.setattr(cli, "OpenAICompatLLM", Mock(return_value=model))
    assert cli.main(["--model", "think", "--trace-file", str(tmp_path)]) == 1
    assert "Не удалось открыть --trace-file" in capsys.readouterr().err
    model.complete.assert_not_called()


@pytest.mark.parametrize(
    ("error_type", "status", "hint"),
    [
        (RateLimitError, 429, "Лимит запросов (429)"),
        (AuthenticationError, 401, "Проверьте OPENROUTER_API_KEY"),
        (APIConnectionError, None, "Проверьте сеть"),
        (APITimeoutError, None, "увеличьте --timeout"),
    ],
)
def test_cli_explains_sdk_error_and_sets_timeout(monkeypatch, capsys, error_type, status, hint):
    http = import_module(DefaultHttpxClient.__bases__[0].__module__.split(".")[0])
    request = http.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    if status is None:
        error = error_type(request=request)
    else:
        response = http.Response(status, request=request)
        error = error_type("raw provider error", response=response, body=None)
    sdk = Mock()
    sdk.chat.completions.create.side_effect = error
    sdk_factory = Mock(return_value=sdk)
    monkeypatch.setattr("agent.llm.OpenAI", sdk_factory)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter")
    monkeypatch.setattr("builtins.input", lambda _: "Запрос")

    assert cli.main(["--model", "think", "--timeout", "2.5", "--no-cache"]) == 1
    assert hint in capsys.readouterr().err
    assert sdk_factory.call_args.kwargs["timeout"] == 2.5
    assert sdk_factory.call_args.kwargs["max_retries"] == 1
    sdk.chat.completions.create.assert_called_once()


def test_aicrew_checks_tools_without_sdk(tmp_path, monkeypatch, capsys):
    config = _config_file(tmp_path, "tools: [read_file]")
    sdk = Mock(side_effect=AssertionError("SDK should not be initialized"))
    monkeypatch.setattr("agent.llm.OpenAI", sdk)
    assert cli.main(["--provider", "aicrew", "--config", str(config), "--check-config"]) == 0
    assert "read_file" in capsys.readouterr().out
    sdk.assert_not_called()


@pytest.mark.parametrize("fails_on_fallback", [False, True])
def test_aicrew_capacity_stops_the_turn_without_another_model_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fails_on_fallback: bool,
) -> None:
    http = import_module(DefaultHttpxClient.__bases__[0].__module__.split(".")[0])
    request = http.Request("POST", "https://aicrew.fun/v1/chat/completions")
    capacity_error = RateLimitError(
        "You already have 2 requests running or waiting, which is your limit.",
        response=http.Response(429, request=request),
        body=None,
    )
    primary = Mock()
    analyzer = Mock()
    analyzer.chat.completions.create.side_effect = (
        APIConnectionError(request=request) if fails_on_fallback else capacity_error
    )
    primary.chat.completions.create.side_effect = capacity_error
    monkeypatch.setattr("agent.llm.OpenAI", Mock(side_effect=[primary, analyzer]))
    monkeypatch.setenv("AICREW_API_KEY", "test-aicrew")
    replies = iter(["Напиши сортировку", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(replies))
    trace = tmp_path / "trace.jsonl"

    assert (
        cli.main(
            [
                "--provider",
                "aicrew",
                "--config",
                "clarification",
                "--model",
                "nemo-think",
                "--analysis-model",
                "think",
                "--no-cache",
                "--trace-file",
                str(trace),
            ]
        )
        == 1
    )

    analyzer.chat.completions.create.assert_called_once()
    assert primary.chat.completions.create.call_count == int(fails_on_fallback)
    assert "Дождитесь освобождения места" in capsys.readouterr().err
    record = json.loads(trace.read_text(encoding="utf-8"))
    assert record["status"] == "error"
    assert record["events"][-1]["kind"] == "skill"
    assert record["events"][-1]["status"] == "error"
    assert any(event["data"].get("decision") == "fallback" for event in record["events"]) == (
        fails_on_fallback
    )


@pytest.mark.parametrize("split", [False, True])
def test_aicrew_clarification_uses_schema_then_writes_code(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], split: bool
) -> None:
    summary = "Функция сортировки записей на Python."
    missing_language = {
        "description": "Язык программирования",
        "question": "На каком языке писать?",
        "assumption": "Python",
        "impact": 3,
        "rework": 2,
        "answer_cost": 1,
        "security": False,
        "key": "language",
        "status": "open",
    }
    code = "def sort_records(records):\n    return sorted(records, key=lambda row: row['score'])"
    replies = [
        json.dumps({"intent": "task", "summary": summary, "details": [missing_language], "stop_questions": False}),
        json.dumps({"intent": "task", "summary": summary, "details": [], "stop_questions": False}),
        code,
    ]
    streams = []
    for reply in replies:
        stream = MagicMock()
        stream.__enter__.return_value = stream
        stream.__iter__.return_value = iter(
            [
                SimpleNamespace(
                    usage=None,
                    choices=[
                        SimpleNamespace(delta=SimpleNamespace(content=text), finish_reason=end)
                    ],
                )
                for text, end in [(reply[:10], None), (reply[10:], "stop")]
            ]
        )
        streams.append(stream)

    generator_sdk = Mock()
    analyzer_sdk = Mock() if split else generator_sdk
    if split:
        generator_sdk.chat.completions.create.side_effect = streams[2:]
        analyzer_sdk.chat.completions.create.side_effect = streams[:2]
    else:
        generator_sdk.chat.completions.create.side_effect = streams
    factory = Mock(side_effect=[generator_sdk, analyzer_sdk])
    monkeypatch.setattr("agent.llm.OpenAI", factory)
    monkeypatch.setenv("AICREW_API_KEY", "test-aicrew")
    inputs = iter(["Напиши сортировку", "На Python", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))

    args = ["--provider", "aicrew", "--config", "clarification", "--model", "think", "--no-cache"]
    if split:
        args += ["--analysis-model", "fast-model"]
    assert cli.main(args) == 0
    output = capsys.readouterr().out
    assert "Агент: 1. На каком языке писать?" in output
    assert f"Агент: {code}" in output
    analysis_request, followup_request = [
        call.kwargs for call in analyzer_sdk.chat.completions.create.call_args_list[:2]
    ]
    answer_request = generator_sdk.chat.completions.create.call_args.kwargs
    for request in (analysis_request, followup_request):
        assert request["response_format"] == {
            "type": "json_schema",
            "json_schema": {"name": "response", "schema": SCHEMA, "strict": True},
        }
        assert "extra_body" not in request
        assert request["stream"] is True
        assert request["model"] == ("fast-model" if split else "think")
    assert "response_format" not in answer_request
    assert answer_request["model"] == "think"
    assert answer_request["messages"][-2]["content"] == "1. На каком языке писать?"


def test_providers_use_separate_keys_and_cache(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter")
    monkeypatch.delenv("AICREW_API_KEY", raising=False)
    args = ["--model", "think", "--cache-dir", str(tmp_path), "--trace"]
    assert cli.main([*args, "--provider", "aicrew"]) == 1
    assert "AICREW_API_KEY" in capsys.readouterr().err
    monkeypatch.setenv("AICREW_API_KEY", "test-aicrew")

    openrouter_sdk = Mock()
    aicrew_sdk = Mock()
    stream = MagicMock()
    stream.__enter__.return_value = stream
    stream.__iter__.return_value = iter(
        [
            SimpleNamespace(
                usage=None,
                choices=[
                    SimpleNamespace(delta=SimpleNamespace(content="AICrew"), finish_reason="stop")
                ],
            ),
        ]
    )
    aicrew_sdk.chat.completions.create.return_value = stream
    sdk_factory = Mock(side_effect=[openrouter_sdk, aicrew_sdk, aicrew_sdk])
    monkeypatch.setattr("agent.llm.OpenAI", sdk_factory)

    prompt = cli.load_config("bare").system_prompt
    messages = [{"role": "system", "content": prompt}, {"role": "user", "content": "Запрос"}]
    CachedLLM(FakeLLM(["OpenRouter"]), model="think", cache_dir=tmp_path).complete(messages)
    assert len(list(tmp_path.glob("*.json"))) == 1
    trace = tmp_path / "trace.jsonl"
    for provider, reply, tokens in [
        ("openrouter", "OpenRouter", "0/0"),
        ("aicrew", "AICrew", "нет данных"),
        ("aicrew", "AICrew", "0/0"),
    ]:
        inputs = iter(["Запрос", "/exit"])
        monkeypatch.setattr("builtins.input", lambda _, inputs=inputs: next(inputs))
        assert (
            cli.main([*args, "--provider", provider, "--timeout", "4", "--trace-file", str(trace)])
            == 0
        )
        output = capsys.readouterr().out
        assert f"Агент: {reply}" in output
        assert tokens in output
    rows = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    assert [row["provider"] for row in rows] == ["openrouter", "aicrew", "aicrew"]
    assert [row["usage"] for row in rows] == [
        {"input_tokens": 0, "output_tokens": 0},
        None,
        {"input_tokens": 0, "output_tokens": 0},
    ]
    assert len(list((tmp_path / "aicrew").glob("*.json"))) == 1
    assert [
        (call.kwargs["base_url"], call.kwargs["api_key"], call.kwargs["timeout"])
        for call in sdk_factory.call_args_list
    ] == [
        ("https://openrouter.ai/api/v1", "test-openrouter", 4.0),
        ("https://aicrew.fun/v1", "test-aicrew", 4.0),
        ("https://aicrew.fun/v1", "test-aicrew", 4.0),
    ]
    openrouter_sdk.chat.completions.create.assert_not_called()
    aicrew_sdk.chat.completions.create.assert_called_once()


def test_terminal_paste_is_one_turn(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(cli, "default_root", lambda: tmp_path)
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    fake = FakeLLM(["Ответ"])
    monkeypatch.setattr(cli, "AICrewLLM", lambda **kwargs: fake)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        pipe.send_text("\x1b[200~Первая\r\n\r\n/exit\r\nПоследняя\x1b[201~\r/exit\r")
        assert cli.main(["--provider=aicrew", "--model=test", "--no-cache"]) == 0
    assert len(fake.calls) == 1
    assert fake.calls[0].messages[-1]["content"] == "Первая\n\n/exit\nПоследняя"


def test_explicit_multiline_input(monkeypatch) -> None:
    fake = FakeLLM(["Ответ"])
    monkeypatch.setattr(cli, "AICrewLLM", lambda **kwargs: fake)
    lines = iter(["/paste", "def f():", "    pass", "", "# конец", "/end", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(lines))
    assert cli.main(["--provider=aicrew", "--model=test", "--no-cache"]) == 0
    assert len(fake.calls) == 1
    assert fake.calls[0].messages[-1]["content"] == "def f():\n    pass\n\n# конец"


def test_multiple_skill_flags_are_additive_and_unique(capsys):
    assert cli.main([
        "--config", "testing", "--skill", "review", "--skill", "testing",
        "--skill", "clarification", "--check-config",
    ]) == 0
    assert "Скилы: clarification, testing, review" in capsys.readouterr().out
    assert cli.main([
        "--config", "testing", "--skill", "review", "--tool", "run_python", "--check-config",
    ]) == 0
    assert cli.main(["--config","review","--tool","run_python","--check-config"]) == 1
    assert "review" in capsys.readouterr().err


def test_details_local_only_and_compact_trace(monkeypatch, tmp_path, capsys):
    request = {
        "id": "p",
        "type": "function",
        "function": {"name": "run_python", "arguments": json.dumps({"code":"raise ValueError('example')"})},
    }
    fake = FakeLLM([LLMResponse("", tool_calls=[request]), "Ошибка"])
    monkeypatch.setattr(cli, "OpenAICompatLLM", lambda **kwargs: fake)
    answers = iter(["Проверь", "/details", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    trace = tmp_path / "trace.jsonl"
    assert cli.main(["--model","fake","--trace","--tool","run_python","--workspace",str(tmp_path),
                     "--no-cache","--trace-file",str(trace),"--max-tool-calls=1"]) == 0
    compact,details = capsys.readouterr().out.split("Ход:")
    assert "exit_code=1" in compact and "Traceback" not in compact
    assert "ValueError: example" in details and len(fake.calls)==2
    assert "example" not in trace.read_text()
    assert json.loads(trace.read_text())["events"][1]["data"]["exit_code"]==1


def test_auto_default_workspace_and_permissions(tmp_path, monkeypatch, capsys):
    from agent.workspaces import access

    monkeypatch.setattr(cli, "default_root", lambda: tmp_path)
    assert cli.main(["--config", "auto", "--check-config"]) == 0
    assert ", ".join(access("execute")) in capsys.readouterr().out
    assert not list(tmp_path.iterdir())

    def dialogue(agent, args, config, trace_file):
        assert agent.ask
        assert config.tools == access("execute")
        assert agent.workspace.parent == tmp_path
        assert agent.workspace.is_dir()
        return 0

    monkeypatch.setattr(cli, "_dialogue", dialogue)
    monkeypatch.setattr(cli, "OpenAICompatLLM", lambda **kw: cli.FakeLLM([]))
    assert cli.main(["--config", "auto", "--model", "test"]) == 0
