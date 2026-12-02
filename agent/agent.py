"""Ведение одного диалога, его истории и трассы вызовов модели."""

from collections.abc import Sequence

from agent.llm import TracedLLM
from agent.types import Event, LLMClient, Message, Reply, Skill, Turn


class Agent:
    def __init__(
        self,
        llm_client: LLMClient,
        system_prompt: str,
        skills: Sequence[Skill] = (),
    ) -> None:
        self.history: list[Message] = []
        self.trace: list[Event] = []
        self._system_prompt = system_prompt
        self._skills = tuple(skills)

        model_name = getattr(llm_client, "model", type(llm_client).__name__)
        self._llm_client = TracedLLM(
            llm_client=llm_client,
            trace=self.trace,
            model_name=model_name,
        )

    def send(self, text: str) -> str:
        self.history.append({"role": "user", "content": text})

        for skill in self._skills:
            turn = Turn(
                history=self.history,
                user_text=text,
                llm_client=self._llm_client,
                notes=[],
                state={},
                trace=self.trace,
            )
            decision = skill.before(turn)

            if isinstance(decision, Reply):
                self.history.append({"role": "assistant", "content": decision.text})
                return decision.text

        messages: list[Message] = [
            {"role": "system", "content": self._system_prompt},
            *self.history,
        ]
        response = self._llm_client.complete(messages)

        self.history.append({"role": "assistant", "content": response.text})
        return response.text
