"""Cache model responses in JSON files, one file per request."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Unpack, cast

from agent.types import LLMClient, LLMResponse, Message, ToolLLMClient, ToolOptions, Usage

DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / "cache"


class CachedLLM:
    def __init__(
        self,
        client: LLMClient,
        model: str,
        cache_dir: str | Path = DEFAULT_CACHE_DIR,
        enabled: bool = True,
    ):
        self.client = client
        self.model = model
        self.cache_dir = Path(cache_dir)
        self.enabled = enabled

    def complete(
        self,
        messages: list[Message],
        json_schema: dict | None = None,
        temperature: float = 0.0,
        **tool_options: Unpack[ToolOptions],
    ) -> LLMResponse:
        llm_client = cast(ToolLLMClient, self.client)
        if tool_options.get("tools") is None:
            tool_options.pop("tools", None)
        if tool_options.get("tool_choice") is None:
            tool_options.pop("tool_choice", None)
        if not self.enabled:
            return llm_client.complete(
                messages, json_schema=json_schema, temperature=temperature, **tool_options
            )

        request = {
            "model": self.model,
            "messages": messages,
            "json_schema": json_schema,
            "temperature": float(temperature),
            **tool_options,
        }
        request_json = json.dumps(request, sort_keys=True, ensure_ascii=False)
        key = hashlib.sha256(request_json.encode("utf-8")).hexdigest()
        path = self.cache_dir / f"{key}.json"

        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            data = None
        if isinstance(data, dict):
            text = data.get("text")
            calls = data.get("tool_calls", [])
            reasoning = data.get("reasoning_details", [])
            if (
                isinstance(text, str)
                and (text.strip() or calls)
                and isinstance(calls, list)
                and isinstance(reasoning, list)
                and all(isinstance(item, dict) for item in [*calls, *reasoning])
            ):
                return LLMResponse(
                    text=text, usage=Usage(), tool_calls=calls, reasoning_details=reasoning
                )

        response = llm_client.complete(
            messages, json_schema=json_schema, temperature=temperature, **tool_options
        )
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(asdict(response), ensure_ascii=False)
        temporary_path = None
        try:
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.cache_dir, delete=False
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                temporary_file.write(payload)
            temporary_path.replace(path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
        return response
