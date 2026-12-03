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

    prompt_additions = config_data.get("prompt_additions", [])
    if not isinstance(prompt_additions, list) or not all(
        isinstance(file_name, str) and file_name.strip() for file_name in prompt_additions
    ):
        raise ValueError(f"Поле prompt_additions в {config_path} должно быть списком путей")

    prompt_files = [prompt_file, *prompt_additions]
    system_prompt = "\n\n".join(
        (config_path.parent / file_name).read_text(encoding="utf-8").strip()
        for file_name in prompt_files
    )

    return AgentConfig(name=name, system_prompt=system_prompt)
