"""Run one dialogue and apply the configured skill hooks."""

from collections.abc import Sequence
from pathlib import Path
from time import perf_counter

from agent.llm import TracedLLM
from agent.tools import DEFAULT_MAX_TOOL_CALLS, Tool, ToolRunner
from agent.types import AgentProtocol, Continue, Event, LLMClient, Message, Reply, Skill, Turn


class Agent(AgentProtocol):
    def __init__(
        self,
        llm: LLMClient,
        system_prompt: str,
        skills: Sequence[Skill],
        *,
        tools: list[Tool] | None = None,
        workspace: str | Path = ".",
        max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
    ) -> None:
        self.history: list[Message] = []
        self.trace: list[Event] = []
        self.llm = TracedLLM(llm, self.trace)
        self.system_prompt = system_prompt
        self.skills = tuple(skills)
        self._states: list[dict] = [{} for _ in self.skills]
        self._tools = ToolRunner(tools, Path(workspace), max_tool_calls) if tools else None

    def send(self, text: str) -> str:
        self.history.append({"role": "user", "content": text})
        notes: list[str] = []
        turns = [
            Turn(self.history, text, self.llm, notes, state, self.trace) for state in self._states
        ]
        for skill, turn in zip(self.skills, turns):
            decision = self._before(skill, turn)
            if isinstance(decision, Reply):
                return self._reply(decision.text)

        prompt = "\n\n".join([self.system_prompt, *notes])
        messages = [{"role": "system", "content": prompt}, *self.history]
        if self._tools is None:
            reply = self.llm.complete(messages).text
        else:
            reply = self._tools.complete(self.llm, messages, self.trace)
        for skill, turn in zip(self.skills, turns):
            reply = self._after(skill, turn, reply)
        return self._reply(reply)

    def _reply(self, reply: str) -> str:
        self.history.append({"role": "assistant", "content": reply})
        return reply

    def _before(self, skill: Skill, turn: Turn) -> Reply | Continue:
        notes = turn.notes.copy()
        started = perf_counter()
        try:
            result = skill.before(turn)
            if isinstance(result, Reply):
                if not isinstance(result.text, str):
                    raise TypeError("Reply.text must be a string")
                data = {**result.data, "hook": "before", "decision": "reply"}
            elif isinstance(result, Continue):
                data = {"hook": "before", "decision": "continue"}
            else:
                raise TypeError("before must return Reply or Continue")
        except Exception as exc:  # noqa: BLE001 - Isolate failures in skill hooks.
            turn.notes[:] = notes
            self._skill_error(skill, "before", started, exc)
            return Continue()
        self.trace.append(
            Event("skill", skill.name, data, round((perf_counter() - started) * 1000))
        )
        return result

    def _after(self, skill: Skill, turn: Turn, reply: str) -> str:
        started = perf_counter()
        try:
            updated = skill.after(turn, reply)
            if not isinstance(updated, str):
                raise TypeError("after must return a string")
        except Exception as exc:  # noqa: BLE001 - Preserve the reply when a skill fails.
            self._skill_error(skill, "after", started, exc)
            return reply
        data = {"hook": "after", "changed": updated != reply}
        self.trace.append(
            Event("skill", skill.name, data, round((perf_counter() - started) * 1000))
        )
        return updated

    def _skill_error(self, skill: Skill, hook: str, started: float, exc: Exception) -> None:
        data = {"hook": hook, "error": str(exc), "type": type(exc).__name__}
        self.trace.append(
            Event("error", skill.name, data, round((perf_counter() - started) * 1000))
        )
