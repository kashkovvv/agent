from pathlib import Path

import pytest

from agent.agent import Agent
from agent.config import load_config
from agent.llm import FakeLLM
from agent.types import LLMResponse, Usage


def test_bare_config_loads_prompt_relative_to_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)

    config = load_config(project_root / "configs" / "bare.yaml")
    expected_prompt = (
        (project_root / "agent" / "prompts" / "base.md").read_text(encoding="utf-8").strip()
    )
    assert config.name == "bare"
    assert config.system_prompt == expected_prompt

    fake_llm_client = FakeLLM([LLMResponse(text="Готово", usage=Usage())])
    agent = Agent(llm_client=fake_llm_client, system_prompt=config.system_prompt)

    assert agent.send("Напиши сортировку.") == "Готово"
    assert fake_llm_client.calls[0].messages[0] == {
        "role": "system",
        "content": expected_prompt,
    }


def test_prompt_only_appends_clarification_rules() -> None:
    project_root = Path(__file__).resolve().parents[1]
    bare_config = load_config(project_root / "configs" / "bare.yaml")
    prompt_only_config = load_config(project_root / "configs" / "prompt_only.yaml")
    rules_path = project_root / "skills" / "clarification" / "instruction.md"
    rules = rules_path.read_text(encoding="utf-8").strip()

    assert prompt_only_config.name == "prompt_only"
    assert prompt_only_config.system_prompt == f"{bare_config.system_prompt}\n\n{rules}"


def test_config_rejects_string_instead_of_prompt_additions_list(tmp_path: Path) -> None:
    config_path = tmp_path / "invalid.yaml"
    config_path.write_text(
        "name: invalid\nsystem_prompt: base.md\nprompt_additions: instruction.md\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="prompt_additions"):
        load_config(config_path)
