"""Cache model responses in JSON files, one file per request."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TypedDict, cast

from agent.types import LLMClient, LLMResponse, Message, ToolLLMClient, Usage

DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / "cache"


class _ToolOptions(TypedDict, total=False):
    tools: list[dict]
    tool_choice: str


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
        *,
        tools: list[dict] | None = None,
        tool_choice: str | None = None,
    ) -> LLMResponse:
        tool_options: _ToolOptions = {}
        if tools is not None:
            tool_options["tools"] = tools
        if tool_choice is not None:
            tool_options["tool_choice"] = tool_choice
        client = cast(ToolLLMClient, self.client)
        if not self.enabled:
            return client.complete(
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

        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            return LLMResponse(
                text=data["text"],
                usage=Usage(),  # No model call, so no tokens spent on this request.
                tool_calls=data["tool_calls"],
                reasoning_details=data.get("reasoning_details", []),
            )

        response = client.complete(
            messages, json_schema=json_schema, temperature=temperature, **tool_options
        )
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        # Publish only complete entries so simultaneous CLI sessions can share the cache.
        temporary_path = None
        try:
            with NamedTemporaryFile(
                mode="w", dir=self.cache_dir, encoding="utf-8", delete=False
            ) as entry:
                temporary_path = Path(entry.name)
                json.dump(asdict(response), entry, ensure_ascii=False)
            temporary_path.replace(path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
        return response
