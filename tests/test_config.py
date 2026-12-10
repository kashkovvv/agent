import sys
from pathlib import Path
from types import ModuleType

import pytest

from agent.config import (
    SKILL_REGISTRY,
    AgentConfig,
    ConfigError,
    SkillConfig,
    build_agent,
    load_config,
)
from agent.llm import FakeLLM
from agent.types import LLMResponse, Reply, Skill, Turn, Usage

CLARIFICATION_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "clarification.yaml"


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
    agent = build_agent(config, llm_client=fake_llm_client)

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

    with pytest.raises(ConfigError, match="prompt_additions"):
        load_config(config_path)


def test_build_agent_uses_skill_options_from_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class AskSkill(Skill):
        def before(self, turn: Turn) -> Reply:
            return Reply(text=self.options["question"])

    monkeypatch.setitem(SKILL_REGISTRY, "ask", AskSkill)

    (tmp_path / "base.md").write_text("Помогай писать код.", encoding="utf-8")
    config_path = tmp_path / "demo.yaml"
    config_path.write_text(
        "name: demo\n"
        "system_prompt: base.md\n"
        "skills:\n"
        "  - name: ask\n"
        "    options:\n"
        "      question: На каком языке писать?\n",
        encoding="utf-8",
    )

    fake_llm_client = FakeLLM([])
    agent = build_agent(load_config(config_path), llm_client=fake_llm_client)

    assert agent.send("Напиши сортировку.") == "На каком языке писать?"
    assert fake_llm_client.calls == []


def test_build_agent_rejects_unknown_skill() -> None:
    config = AgentConfig(
        name="demo",
        system_prompt="Помогай писать код.",
        skills=[SkillConfig(name="missing", options={})],
    )

    with pytest.raises(ConfigError, match="missing"):
        build_agent(config, llm_client=FakeLLM([]))


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("name: [\n", "Некорректный YAML"),
        ("- demo\n", "YAML-словарь"),
        ("name: demo\nsystem_prompt: base.md\nskills: ask\n", "skills"),
        ("name: demo\nsystem_prompt: base.md\nskills: [{name: ask, options: []}]\n", "ask"),
    ],
)
def test_load_config_reports_invalid_content(tmp_path: Path, content: str, message: str) -> None:
    config_path = tmp_path / "invalid.yaml"
    config_path.write_text(content, encoding="utf-8")

    with pytest.raises(ConfigError, match=message):
        load_config(config_path)


def test_load_config_reports_missing_prompt_as_file_error(tmp_path: Path) -> None:
    config_path = tmp_path / "demo.yaml"
    config_path.write_text("name: demo\nsystem_prompt: missing.md\n", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="missing.md"):
        load_config(config_path)


def test_clarification_config_passes_options_to_skill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class StubClarificationSkill(Skill):
        def before(self, turn: Turn) -> Reply:
            assert self.options == {
                "threshold": 8,
                "max_questions": 3,
                "max_total": 5,
                "confirm_summary": False,
            }
            return Reply(text="Какие записи нужно сортировать?")

    module = ModuleType("skills.clarification.skill")
    module.__dict__["ClarificationSkill"] = StubClarificationSkill
    monkeypatch.setitem(sys.modules, module.__name__, module)

    fake_llm_client = FakeLLM([])
    agent = build_agent(load_config(CLARIFICATION_CONFIG), llm_client=fake_llm_client)

    assert agent.send("Напиши сортировку.") == "Какие записи нужно сортировать?"
    assert fake_llm_client.calls == []


def test_clarification_config_explains_missing_skill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "skills.clarification.skill", None)

    config = load_config(CLARIFICATION_CONFIG)

    with pytest.raises(ConfigError, match="ClarificationSkill"):
        build_agent(config, llm_client=FakeLLM([]))


@pytest.mark.parametrize(
    ("settings", "error"),
    [
        ("tools: read_file", "tools"),
        ("tools: [read_file, read_file]", "уникальными"),
        ("tools: [unknown]", "Неизвестный инструмент"),
        ("max_tool_calls: true", "max_tool_calls"),
        ("max_tool_calls: 0", "max_tool_calls"),
    ],
)
def test_config_rejects_invalid_tool_settings(tmp_path: Path, settings: str, error: str) -> None:
    (tmp_path / "base.md").write_text("Помогай писать код.", encoding="utf-8")
    path = tmp_path / "tools.yaml"
    path.write_text(f"name: tools\nsystem_prompt: base.md\n{settings}\n", encoding="utf-8")

    with pytest.raises(ConfigError, match=error):
        build_agent(load_config(path), llm_client=FakeLLM([]))


def test_build_agent_resolves_named_configs_outside_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    fake = FakeLLM(["Ответ bare", "Ответ prompt_only"])

    assert build_agent("bare", fake).send("Запрос") == "Ответ bare"
    assert build_agent("prompt_only", fake).send("Запрос") == "Ответ prompt_only"
    base, prompt_only = (call.messages[0]["content"] for call in fake.calls)
    assert prompt_only.startswith(f"{base}\n\n")
    assert all(call.tools is None for call in fake.calls)
