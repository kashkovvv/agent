"""Загрузка конфигурации агента и системного промпта"""

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class AgentConfig:
    name: str
    system_prompt: str


def load_config(path: str | Path) -> AgentConfig:
    config_path = Path(path)
    config_data = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    if not isinstance(config_data, dict):
        raise TypeError(f"В файле {config_path} ожидается YAML-словарь")

    name = config_data.get("name")
    prompt_file = config_data.get("system_prompt")

    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"Поле name в {config_path} должно быть непустой строкой")
    if not isinstance(prompt_file, str) or not prompt_file.strip():
        raise ValueError(f"Поле system_prompt в {config_path} должно быть непустой строкой")

    prompt_path = config_path.parent / prompt_file
    system_prompt = prompt_path.read_text(encoding="utf-8").strip()

    return AgentConfig(name=name, system_prompt=system_prompt)
