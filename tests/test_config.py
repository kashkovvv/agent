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
