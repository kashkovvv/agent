"""Load YAML agent variants and resolve their skills and tools."""

from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

import yaml

from agent.agent import Agent
from agent.tools import DEFAULT_MAX_TOOL_CALLS, TOOL_REGISTRY
from agent.types import LLMClient, Skill

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def _clarification_skill(**options) -> Skill:
    module_name = "skills.clarification.skill"
    missing_skill = f"Skill 'clarification' requires {module_name}.ClarificationSkill"
    try:
        module = import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name != module_name:
            raise
        raise ValueError(missing_skill) from exc
    skill_class = getattr(module, "ClarificationSkill", None)
    if skill_class is None:
        raise ValueError(missing_skill)
    return skill_class(**options)


SKILL_REGISTRY: dict[str, Callable[..., Skill]] = {"clarification": _clarification_skill}


@dataclass
class AgentConfig:
    name: str
    system_prompt: str
    skills: list[tuple[str, dict]]
    tools: list[str]
    max_tool_calls: int


def _string_list(config: dict, key: str) -> list[str]:
    values = config.get(key, [])
    if not isinstance(values, list) or not all(isinstance(item, str) and item for item in values):
        raise ValueError(f"{key} must be a list of non-empty strings")
    return values


def _skill_options(config: dict) -> list[tuple[str, dict]]:
    entries = config.get("skills", [])
    if not isinstance(entries, list):
        raise TypeError("skills must be a list of mappings with name and optional options")
    skills = []
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) - {"name", "options"}:
            raise ValueError("Each skill must have a name and optional options")
        name, options = entry.get("name"), entry.get("options", {})
        if not isinstance(name, str) or not name:
            raise ValueError("Skill name must be a non-empty string")
        if not isinstance(options, dict) or not all(isinstance(key, str) for key in options):
            raise ValueError(f"Options for skill {name!r} must be a mapping with string keys")
        skills.append((name, options))
    return skills


def load_config(config: str | Path) -> AgentConfig:
    path = Path(config)
    if not path.is_file() and str(path) == path.name and not path.suffix:
        path = CONFIG_DIR / f"{path.name}.yaml"

    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Cannot load config {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise TypeError(f"Config {path} must be a YAML mapping")
    if "model" in data:
        raise ValueError("Choose the model at launch with --model, outside the YAML config")

    name, prompt = data.get("name"), data.get("system_prompt")
    if not isinstance(name, str) or not name or not isinstance(prompt, str) or not prompt:
        raise ValueError(f"Config {path} requires non-empty name and system_prompt strings")
    prompt_files = [prompt, *_string_list(data, "prompt_additions")]
    try:
        system_prompt = "\n\n".join(
            (path.parent / filename).read_text(encoding="utf-8").strip()
            for filename in prompt_files
        )
    except OSError as exc:
        raise ValueError(f"Cannot read prompt for config {path}: {exc}") from exc

    max_calls = data.get("max_tool_calls", DEFAULT_MAX_TOOL_CALLS)
    if type(max_calls) is not int or max_calls < 1:
        raise ValueError("max_tool_calls must be a positive integer")
    return AgentConfig(
        name, system_prompt, _skill_options(data), _string_list(data, "tools"), max_calls
    )


def build_agent(
    config: AgentConfig | str | Path,
    llm: LLMClient,
    *,
    workspace: str | Path = ".",
) -> Agent:
    if not isinstance(config, AgentConfig):
        config = load_config(config)
    skills = []
    for name, options in config.skills:
        if name not in SKILL_REGISTRY:
            raise ValueError(f"Unknown skill {name!r} in config {config.name!r}")
        skills.append(SKILL_REGISTRY[name](**options))
    tools = []
    for name in config.tools:
        if name not in TOOL_REGISTRY:
            raise ValueError(f"Unknown tool {name!r} in config {config.name!r}")
        tools.append(TOOL_REGISTRY[name])
    return Agent(
        llm,
        config.system_prompt,
        skills,
        tools=tools,
        workspace=workspace,
        max_tool_calls=config.max_tool_calls,
    )
