"""Загрузка конфигурации агента и системного промпта"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path

import yaml

from agent.agent import Agent
from agent.tools import DEFAULT_MAX_TOOL_CALLS, TOOL_REGISTRY
from agent.types import LLMClient, Skill
from skills.review import ReviewSkill
from skills.testing import TestingSkill

SKILL_ALIASES = {"code_review": "review"}

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


class ConfigError(ValueError):
    """Некорректное содержимое конфигурации агента."""


def _create_clarification_skill(**options) -> Skill:
    module_name = "skills.clarification.skill"
    missing_class_message = (
        f"Для конфига clarification нужен класс {module_name}.ClarificationSkill"
    )

    try:
        module = import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name != module_name:
            raise
        raise ConfigError(missing_class_message) from exc

    skill_class = getattr(module, "ClarificationSkill", None)
    if skill_class is None:
        raise ConfigError(missing_class_message)

    return skill_class(**options)


SKILL_REGISTRY: dict[str, Callable[..., Skill]] = {
    "clarification": _create_clarification_skill,
    "testing": TestingSkill,
    "review": ReviewSkill,
}


@dataclass
class SkillConfig:
    name: str
    options: dict


@dataclass
class AgentConfig:
    name: str
    system_prompt: str
    skills: list[SkillConfig] = field(default_factory=list)
    tools: list[str] = field(default_factory=list)
    max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS
    available: list[str] | None = None


def load_config(path: str | Path, *, extra_skills: Sequence[str] = ()) -> AgentConfig:
    config_path = Path(path)
    if str(path) in SKILL_ALIASES and not config_path.exists():
        config_path = CONFIG_DIR / f"{SKILL_ALIASES[str(path)]}.yaml"
    if str(path) == config_path.name and not config_path.suffix and not config_path.is_file():
        config_path = CONFIG_DIR / f"{config_path.name}.yaml"
    config_text = config_path.read_text(encoding="utf-8")
    try:
        config_data = yaml.safe_load(config_text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Некорректный YAML в {config_path}: {exc}") from exc

    if not isinstance(config_data, dict):
        raise ConfigError(f"В файле {config_path} ожидается YAML-словарь")
    if "model" in config_data:
        raise ConfigError(f"Укажи модель при запуске через --model. Конфиг: {config_path}")
    if "provider" in config_data:
        raise ConfigError(f"Укажи провайдера при запуске через --provider. Конфиг: {config_path}")

    name = config_data.get("name")
    prompt_file = config_data.get("system_prompt")

    if not isinstance(name, str) or not name.strip():
        raise ConfigError(f"Поле name в {config_path} должно быть непустой строкой")
    if not isinstance(prompt_file, str) or not prompt_file.strip():
        raise ConfigError(f"Поле system_prompt в {config_path} должно быть непустой строкой")

    prompt_additions = config_data.get("prompt_additions", [])
    if not isinstance(prompt_additions, list) or not all(
        isinstance(file_name, str) and file_name.strip() for file_name in prompt_additions
    ):
        raise ConfigError(f"Поле prompt_additions в {config_path} должно быть списком путей")

    skills = _load_skills(config_data, config_path)
    for name_to_add in dict.fromkeys(extra_skills):
        name_to_add = SKILL_ALIASES.get(name_to_add, name_to_add)
        if not any(skill.name == name_to_add for skill in skills):
            skills.append(SkillConfig(name_to_add, {}))
    if extra_skills:
        # Clarification can end a turn before any code quality work starts.
        skills.sort(key=lambda skill: skill.name != "clarification")
    tools = config_data.get("tools", [])
    if not isinstance(tools, list) or not all(isinstance(tool, str) and tool for tool in tools):
        raise ConfigError(f"Поле tools в {config_path} должно быть списком имён инструментов")
    if len(set(tools)) != len(tools):
        raise ConfigError(f"В tools в {config_path} имена инструментов должны быть уникальными")
    max_tool_calls = config_data.get("max_tool_calls", DEFAULT_MAX_TOOL_CALLS)
    if type(max_tool_calls) is not int or max_tool_calls < 1:
        raise ConfigError(f"Поле max_tool_calls в {config_path} должно быть положительным целым")
    prompt_files = [prompt_file, *prompt_additions]
    system_prompt = "\n\n".join(
        (config_path.parent / file_name).read_text(encoding="utf-8").strip()
        for file_name in prompt_files
    )

    return AgentConfig(
        name=name,
        system_prompt=system_prompt,
        skills=skills,
        tools=tools,
        max_tool_calls=max_tool_calls,
    )


def _load_skills(config_data: dict, config_path: Path) -> list[SkillConfig]:
    entries = config_data.get("skills", [])
    if not isinstance(entries, list):
        raise ConfigError(f"Поле skills в {config_path} должно быть списком")

    skills: list[SkillConfig] = []
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) - {"name", "options"}:
            raise ConfigError(f"У элемента skills в {config_path} допустимы только name и options")

        name = entry.get("name")
        options = entry.get("options", {})

        if not isinstance(name, str) or not name.strip():
            raise ConfigError(f"Имя скила в {config_path} должно быть непустой строкой")
        if not isinstance(options, dict) or not all(isinstance(key, str) for key in options):
            raise ConfigError(
                f"Настройки скила {name!r} в {config_path} должны быть словарём со строковыми ключами"
            )

        name = SKILL_ALIASES.get(name, name)
        if any(s.name == name for s in skills):
            raise ConfigError(f"Повторный скил {name}")
        skills.append(SkillConfig(name=name, options=options))

    return skills


def build_agent(
    config: AgentConfig | str | Path,
    llm_client: LLMClient,
    *,
    skill_llm_client: LLMClient | None = None,
    workspace: str | Path = ".",
) -> Agent:
    if not isinstance(config, AgentConfig):
        config = load_config(config)
    skills: list[Skill] = []

    for skill_config in config.skills:
        skill_factory = SKILL_REGISTRY.get(skill_config.name)
        if skill_factory is None:
            raise ConfigError(f"Неизвестный скил {skill_config.name!r} в конфиге {config.name!r}")

        skills.append(skill_factory(**skill_config.options))

    tools = []
    for name in config.tools:
        tool = TOOL_REGISTRY.get(name)
        if tool is None:
            raise ConfigError(f"Неизвестный инструмент {name!r} в конфиге {config.name!r}")
        tools.append(tool)

    from agent.catalog import CATALOG

    automatic = config.name == "auto"
    available = list(CATALOG) if config.available is None else config.available
    if automatic and config.skills:
        raise ConfigError(
            "Для auto используйте каталог доступных навыков вместо обязательных --skill"
        )
    if automatic and "run_python" in config.tools:
        raise ConfigError("В auto используйте run_program вместо доверенного run_python")
    return Agent(
        catalog={k: CATALOG[k] for k in available} if automatic else None,
        llm_client=llm_client,
        system_prompt=config.system_prompt,
        skills=skills,
        skill_llm_client=skill_llm_client,
        tools=tools,
        workspace=workspace,
        max_tool_calls=config.max_tool_calls,
    )
