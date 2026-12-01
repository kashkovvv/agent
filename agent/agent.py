"""Ведение одного диалога, его истории и трассы вызовов модели."""

from agent.llm import TracedLLM
from agent.types import Event, LLMClient, Message


class Agent:
    def __init__(self, llm_client: LLMClient, system_prompt: str) -> None:
        self.history: list[Message] = []
        self.trace: list[Event] = []
        self._system_prompt = system_prompt

        model_name = getattr(llm_client, "model", type(llm_client).__name__)
        self._llm_client = TracedLLM(
            llm_client=llm_client,
            trace=self.trace,
            model_name=model_name,
        )

    def send(self, text: str) -> str:
        self.history.append({"role": "user", "content": text})

        messages: list[Message] = [
            {"role": "system", "content": self._system_prompt},
            *self.history,
        ]
        response = self._llm_client.complete(messages)

        self.history.append({"role": "assistant", "content": response.text})
        return response.text
