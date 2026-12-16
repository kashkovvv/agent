import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from agent import menu


def test_menu_launches_aicrew_with_separate_models_and_no_proxies(monkeypatch):
    replies = iter([""] * 9)
    monkeypatch.setattr("builtins.input", lambda _: next(replies))
    monkeypatch.setenv("ALL_PROXY", "socks://example.test")
    monkeypatch.setenv("https_proxy", "http://example.test")
    monkeypatch.setenv("AICREW_API_KEY", "test-aicrew")
    launch = Mock(return_value=subprocess.CompletedProcess([], 0))
    monkeypatch.setattr("agent.menu.subprocess.run", launch)

    assert menu.main([]) == 0

    (command,) = launch.call_args.args
    assert command == [
        sys.executable,
        "-m",
        "agent",
        "--provider",
        "aicrew",
        "--config",
        "clarification",
        "--model",
        "nemo-think",
        "--analysis-model",
        "nemo-fast",
        "--trace",
    ]
    env = launch.call_args.kwargs["env"]
    assert "ALL_PROXY" not in env and "https_proxy" not in env
    assert env["AICREW_API_KEY"] == "test-aicrew"
    assert os.environ["ALL_PROXY"] == "socks://example.test"


def test_menu_passes_advanced_openrouter_settings(tmp_path: Path, monkeypatch):
    (tmp_path / "prompt.md").write_text("Пиши код.", encoding="utf-8")
    config = tmp_path / "custom config.yaml"
    config.write_text(
        "name: custom\nsystem_prompt: prompt.md\n"
        "skills: [{name: clarification}]\ntools: [read_file]\n",
        encoding="utf-8",
    )
    trace = tmp_path / "trace file.jsonl"
    cache_dir = tmp_path / "cache dir"
    replies = iter(
        [
            "1",
            "2",
            "4",
            str(config),
            str(tmp_path),
            "2",
            "provider/example",
            "2",
            "да",
            "нет",
            "да",
            "нет",
            "да",
            "2.5",
            str(trace),
            "15",
            str(cache_dir),
        ]
    )
    monkeypatch.setattr("builtins.input", lambda _: next(replies))
    launch = Mock(return_value=subprocess.CompletedProcess([], 7))
    monkeypatch.setattr("agent.menu.subprocess.run", launch)

    assert menu.main([]) == 7

    (command,) = launch.call_args.args
    assert command[3:] == [
        "--provider",
        "openrouter",
        "--config",
        str(config),
        f"--workspace={tmp_path}",
        "--model",
        "provider/example",
        "--analysis-model",
        menu.MODELS["openrouter"][0],
        "--analysis-no-reasoning",
        "--timeout=2.5",
        f"--trace-file={trace}",
        "--max-tool-calls=15",
        f"--cache-dir={cache_dir}",
    ]
    assert launch.call_args.kwargs["env"] is None


def test_menu_checks_config_without_api_or_model(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("AICREW_API_KEY", raising=False)
    result = subprocess.run(
        [sys.executable, "-m", "agent.menu"],
        input="не номер\n2\n\n\n",
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    assert "Введите номер из списка." in result.stdout
    assert "Вариант: clarification" in result.stdout
    assert "ID модели" not in result.stdout


def test_menu_aicrew_testing_tools(monkeypatch, tmp_path):
    answers = iter(["2", "1", "5", "да", "да", "нет", "да", str(tmp_path)])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    args, _ = menu._launch_settings()
    assert args == [
        "--provider",
        "aicrew",
        "--config",
        "testing",
        "--tool=read_file",
        "--tool=list_directory",
        "--tool=run_python",
        f"--workspace={tmp_path}",
        "--check-config",
    ]


def test_menu_combines_skills(monkeypatch):
    answers = iter(["2", "1", "7", "да", "да", "да", "нет","нет","нет","нет"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    args, _ = menu._launch_settings()
    assert args == [
        "--provider",
        "aicrew",
        "--config",
        "clarification",
        "--skill=review",
        "--skill=testing",
        "--check-config",
    ]
