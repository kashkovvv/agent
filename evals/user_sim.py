"""One simulated user per evaluation dialogue."""

import json
import re
from pathlib import Path

from agent.types import LLMClient, Message
from evals.case_types import TestCase

PROMPT = Path(__file__).with_name("prompts") / "user_sim.md"
LIMIT_REPLY = "Больше вопросов не будет, делай как считаешь нужным"
CODE_BLOCK = re.compile(r"(?ms)^ {0,3}(\x60{3,}|~{3,})[^\n]*\n.*?^ {0,3}\1[\x60~]*[ \t]*$")


class UserSimulator:
    def __init__(self, case: TestCase, llm_client: LLMClient) -> None:
        self.llm_client = llm_client
        self.questions = 0
        self.finished = False
        facts = {"request": case.prompt, "answers": {d.question: d.answer for d in case.critical}}
        self.history: list[Message] = [
            {"role": "system", "content": PROMPT.read_text(encoding="utf-8")},
            {"role": "user", "content": json.dumps(facts, ensure_ascii=False)},
        ]

    def reply(self, agent_text: str) -> str | None:
        if self.finished or CODE_BLOCK.search(agent_text):
            self.finished = True
            return None
        count = sum(line.rstrip().endswith("?") for line in agent_text.splitlines())
        messages = [*self.history, {"role": "user", "content": agent_text}]
        if self.questions + count >= 5:
            answer = LIMIT_REPLY
        else:
            answer = self.llm_client.complete(messages).text
        self.questions += count
        self.history = [*messages, {"role": "assistant", "content": answer}]
        return answer
