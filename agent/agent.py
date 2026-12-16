"""Ведение одного диалога, его истории и трассы вызовов модели."""

from collections.abc import Sequence
from pathlib import Path
from time import perf_counter

from openai import APITimeoutError, RateLimitError

from agent.llm import TracedLLM
from agent.progress import stage
from agent.tools import DEFAULT_MAX_TOOL_CALLS, Tool, ToolRunner
from agent.types import (
    AgentProtocol,
    Continue,
    Event,
    LLMClient,
    Message,
    ProviderCapacityError,
    Reply,
    Skill,
    Turn,
)


class Agent(AgentProtocol):
    def __init__(
        self,
        llm_client: LLMClient,
        system_prompt: str,
        skills: Sequence[Skill] = (),
        *,
        skill_llm_client: LLMClient | None = None,
        tools: Sequence[Tool] | None = None,
        workspace: str | Path = ".",
        max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
    ) -> None:
        self.history: list[Message] = []
        self.trace: list[Event] = []
        self.system_prompt = system_prompt
        self.skills = tuple(sorted(skills, key=lambda skill: skill.order))
        names = tuple(skill.name for skill in self.skills)
        self._skills_states: list[dict] = [{} for _ in self.skills]
        for skill in self.skills:
            allowed = skill.tool_policy(names)
            if allowed is not None:
                forbidden = {tool.name for tool in tools or ()} - allowed
                if forbidden:
                    raise ValueError(
                        f"Скил {skill.name} запрещает инструменты: {', '.join(sorted(forbidden))}"
                    )
        self._tool_runner = (
            ToolRunner(
                tools,
                Path(workspace),
                max_tool_calls,
                create_only=any(s.protect_existing for s in self.skills),
            )
            if tools
            else None
        )

        self._readonly = False
        self._llm_client = TracedLLM(llm_client=llm_client, trace=self.trace)
        self._skill_llm_client = (
            self._llm_client
            if skill_llm_client is None
            else TracedLLM(llm_client=skill_llm_client, trace=self.trace, role="skill")
        )

    def send(self, text: str) -> str:
        if text.strip() == "/readonly":
            self._readonly = True
            return "До конца диалога доступны только инструменты чтения."
        self.history.append({"role": "user", "content": text})
        evidence: list[Message] = []
        runner = self._tool_runner
        enabled = tuple(runner.tools) if runner else ()
        denied = set(enabled) - {"read_file", "list_directory"} if self._readonly else set()

        notes: list[str] = []
        skill_turns: list[tuple[Skill, Turn]] = []
        for skill, skill_state in zip(self.skills, self._skills_states, strict=True):
            turn = Turn(
                history=self.history,
                user_text=text,
                llm_client=self._skill_llm_client,
                notes=notes,
                state=skill_state,
                trace=self.trace,
                skills=tuple(active.name for active in self.skills),
                tools=tuple(name for name in enabled if name not in denied),
                evidence=evidence,
                denied_tools=set(),
                fallback_llm_client=self._llm_client
                if self._skill_llm_client is not self._llm_client
                else None,
            )
            skill_turns.append((skill, turn))
            decision = self._run_before(skill, turn)

            denied.update(turn.denied_tools)
            if isinstance(decision, Reply):
                self.history.append({"role": "assistant", "content": decision.text})
                return decision.text

        turn_system_prompt = "\n\n".join([self.system_prompt, *notes])
        messages: list[Message] = [
            {"role": "system", "content": turn_system_prompt},
            *self.history,
        ]
        if denied and runner:
            safe = [t for t in runner.tools.values() if t.name not in denied]
            runner = (
                ToolRunner(safe, runner.workspace, runner.max_calls, create_only=runner.create_only)
                if safe
                else None
            )
        if runner is None:
            reply = self._llm_client.complete(messages).text
        else:
            reply = runner.complete(self._llm_client, messages, self.trace, evidence=evidence)

        for skill, turn in skill_turns:
            reply = self._run_after(skill, turn, reply)

        self.history.append({"role": "assistant", "content": reply})
        return reply

    def _run_before(self, skill: Skill, turn: Turn) -> Reply | Continue:
        notes_before = turn.notes.copy()
        stage("skill", skill.name, "before")
        event = Event(kind="skill", name=skill.name, data={"hook": "before"})
        start_index = len(self.trace)
        started = perf_counter()
        try:
            decision = skill.before(turn)
            if isinstance(decision, Reply):
                if not isinstance(decision.text, str):
                    raise TypeError("Reply.text must be a string")
                event.data = {**decision.data, "hook": "before", "decision": "reply"}
            elif isinstance(decision, Continue):
                event.data["decision"] = "continue"
            else:
                raise TypeError("before must return Reply or Continue")
            return decision
        except Exception as exc:
            turn.notes[:] = notes_before
            event.status = "error"
            event.data["error"] = str(exc)
            event.data["type"] = type(exc).__name__
            if isinstance(
                exc, (ProviderCapacityError, APITimeoutError, RateLimitError, TimeoutError)
            ):
                raise
            return Continue()
        finally:
            event.ms = max(
                0,
                round((perf_counter() - started) * 1000)
                - sum(e.ms for e in self.trace[start_index:]),
            )
            self.trace.append(event)

    def _run_after(self, skill: Skill, turn: Turn, reply: str) -> str:
        stage("skill", skill.name, "after")
        event = Event(kind="skill", name=skill.name, data={"hook": "after"})
        start_index = len(self.trace)
        started = perf_counter()
        try:
            updated_reply = skill.after(turn, reply)
            if not isinstance(updated_reply, str):
                raise TypeError("after must return a string")
            event.data["changed"] = updated_reply != reply
            return updated_reply
        except Exception as exc:  # noqa: BLE001 - Keep the last successful reply.
            event.status = "error"
            event.data["error"] = str(exc)
            event.data["type"] = type(exc).__name__
            return reply + skill.after_failure
        finally:
            event.ms = max(
                0,
                round((perf_counter() - started) * 1000)
                - sum(e.ms for e in self.trace[start_index:]),
            )
            self.trace.append(event)
