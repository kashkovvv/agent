"""Ведение одного диалога, его истории и трассы вызовов модели."""

from collections.abc import Sequence
from pathlib import Path
from time import perf_counter

from agent.llm import TracedLLM
from agent.tools import DEFAULT_MAX_TOOL_CALLS, Tool, ToolRunner
from agent.types import Continue, Event, LLMClient, Message, Reply, Skill, Turn


class Agent:
    def __init__(
        self,
        llm_client: LLMClient,
        system_prompt: str,
        skills: Sequence[Skill] = (),
        *,
        tools: Sequence[Tool] = (),
        workspace: str | Path = ".",
        max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
    ) -> None:
        self.history: list[Message] = []
        self.trace: list[Event] = []
        self._system_prompt = system_prompt
        self._skills = tuple(skills)
        self._skills_states: list[dict] = [{} for _ in self._skills]
        self._tool_runner = ToolRunner(tools, Path(workspace), max_tool_calls) if tools else None

        model_name = getattr(llm_client, "model", type(llm_client).__name__)
        self._llm_client = TracedLLM(
            llm_client=llm_client,
            trace=self.trace,
            model_name=model_name,
        )

    def send(self, text: str) -> str:
        self.history.append({"role": "user", "content": text})

        notes: list[str] = []
        skill_turns: list[tuple[Skill, Turn]] = []
        for skill, skill_state in zip(self._skills, self._skills_states, strict=True):
            turn = Turn(
                history=self.history,
                user_text=text,
                llm_client=self._llm_client,
                notes=notes,
                state=skill_state,
                trace=self.trace,
            )
            skill_turns.append((skill, turn))
            decision = self._run_before(skill, turn)

            if isinstance(decision, Reply):
                self.history.append({"role": "assistant", "content": decision.text})
                return decision.text

        turn_system_prompt = "\n\n".join([self._system_prompt, *notes])
        messages: list[Message] = [
            {"role": "system", "content": turn_system_prompt},
            *self.history,
        ]
        if self._tool_runner is None:
            reply = self._llm_client.complete(messages).text
        else:
            reply = self._tool_runner.complete(self._llm_client, messages, self.trace)

        for skill, turn in skill_turns:
            reply = self._run_after(skill, turn, reply)

        self.history.append({"role": "assistant", "content": reply})
        return reply

    def _run_before(self, skill: Skill, turn: Turn) -> Reply | Continue:
        notes_before = turn.notes.copy()
        event = Event(kind="skill", name=skill.name, data={"hook": "before"})
        started = perf_counter()
        try:
            decision = skill.before(turn)
            if isinstance(decision, Reply):
                event.data = {**decision.data, "hook": "before", "decision": "reply"}
            else:
                event.data["decision"] = "continue"
            return decision
        except Exception as exc:  # noqa: BLE001 - Continue after a skill failure.
            turn.notes[:] = notes_before
            event.status = "error"
            event.data["error"] = str(exc)
            return Continue()
        finally:
            event.ms = round((perf_counter() - started) * 1000)
            self.trace.append(event)

    def _run_after(self, skill: Skill, turn: Turn, reply: str) -> str:
        event = Event(kind="skill", name=skill.name, data={"hook": "after"})
        started = perf_counter()
        try:
            updated_reply = skill.after(turn, reply)
            event.data["changed"] = updated_reply != reply
            return updated_reply
        except Exception as exc:  # noqa: BLE001 - Keep the last successful reply.
            event.status = "error"
            event.data["error"] = str(exc)
            return reply
        finally:
            event.ms = round((perf_counter() - started) * 1000)
            self.trace.append(event)
