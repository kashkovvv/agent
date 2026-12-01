import json

from agent import Agent
from agent.llm import FakeLLM
from agent.types import Continue, LLMResponse, Reply, Skill, Turn, Usage
from evals.case_loader import load_cases
from evals.judge import evaluate_dialogue


def test_agent_keeps_dialogue_and_trace_across_turns() -> None:
    llm = FakeLLM([LLMResponse("Первый ответ", Usage(12, 4)), "Второй ответ"])
    agent = Agent(llm, "Промпт", [])

    assert agent.send("Первый запрос") == "Первый ответ"
    assert agent.send("Второй запрос") == "Второй ответ"
    user, assistant, following_user, _ = agent.history
    assert user == {"role": "user", "content": "Первый запрос"}
    assert assistant == {"role": "assistant", "content": "Первый ответ"}
    assert llm.calls[0].messages == [{"role": "system", "content": "Промпт"}, user]
    assert llm.calls[1].messages == [
        {"role": "system", "content": "Промпт"},
        user,
        assistant,
        following_user,
    ]
    assert [(event.kind, event.usage) for event in agent.trace] == [
        ("llm", Usage(12, 4)),
        ("llm", Usage()),
    ]


def test_skill_can_ask_using_traced_llm_and_stop_the_turn() -> None:
    class Clarifier(Skill):
        name = "clarifier"

        def before(self, turn: Turn) -> Reply | Continue:
            if turn.state.get("asked"):
                return Continue()
            schema = {"type": "object"}
            result = turn.llm.complete(turn.history, json_schema=schema)
            turn.state["asked"] = True
            return Reply(json.loads(result.text)["question"], {"questions": 1})

        def after(self, turn: Turn, reply: str) -> str:
            return f"{reply}!"

    class Observer(Skill):
        name = "observer"

    llm = FakeLLM([LLMResponse('{"question":"На каком языке?"}', Usage(3, 5)), "Готово"])
    agent = Agent(llm, "Промпт", [Clarifier(), Observer()])

    assert agent.send("Напиши функцию") == "На каком языке?"
    assert len(llm.calls) == 1
    assert llm.calls[0].json_schema == {"type": "object"}
    assert [(event.kind, event.name) for event in agent.trace] == [
        ("llm", "fake"),
        ("skill", "clarifier"),
    ]
    assert agent.trace[0].usage == Usage(3, 5)
    assert agent.trace[1].data == {"hook": "before", "decision": "reply", "questions": 1}
    assert agent.send("Python") == "Готово!"
    assert llm.calls[1].messages[2] == {"role": "assistant", "content": "На каком языке?"}
    assert [event.name for event in agent.trace if event.data.get("hook") == "after"] == [
        "clarifier",
        "observer",
    ]


def test_skill_notes_are_per_turn_and_state_is_per_skill_and_agent() -> None:
    class CountingSkill(Skill):
        # Both instances intentionally have the same registered name.
        name = "counter"

        def before(self, turn: Turn) -> Continue:
            key = self.options["key"]
            assert set(turn.state) <= {key}
            turn.state[key] = turn.state.get(key, 0) + 1
            turn.notes.append(f"{key}={turn.state[key]}")
            return Continue()

        def after(self, turn: Turn, reply: str) -> str:
            key = self.options["key"]
            return f"{reply} {key}={turn.state[key]}"

    skills = [CountingSkill(key="a"), CountingSkill(key="b")]
    llm = FakeLLM(["Код", "Код", "Код"])
    agent = Agent(llm, "Промпт", skills)

    assert agent.send("Первый") == "Код a=1 b=1"
    assert agent.send("Второй") == "Код a=2 b=2"
    assert Agent(llm, "Промпт", skills).send("Новый диалог") == "Код a=1 b=1"
    assert [request.messages[0]["content"] for request in llm.calls] == [
        "Промпт\n\na=1\n\nb=1",
        "Промпт\n\na=2\n\nb=2",
        "Промпт\n\na=1\n\nb=1",
    ]


def test_hook_failures_are_traced_and_remaining_hooks_run() -> None:
    class Broken(Skill):
        name = "broken"

        def before(self, turn: Turn) -> Continue:
            turn.notes.append("partial")
            raise RuntimeError("before failed")

        def after(self, turn: Turn, reply: str) -> str:
            raise RuntimeError("after failed")

    class Working(Skill):
        name = "working"

        def before(self, turn: Turn) -> Continue:
            turn.notes.append("good")
            return Continue()

        def after(self, turn: Turn, reply: str) -> str:
            return f"{reply} OK"

    llm = FakeLLM(["Done"])
    agent = Agent(llm, "Base", [Broken(), Working()])

    assert agent.send("request") == "Done OK"
    assert llm.calls[0].messages[0]["content"] == "Base\n\ngood"
    errors = [event for event in agent.trace if event.kind == "error"]
    assert [(event.name, event.data["hook"], event.data["error"]) for event in errors] == [
        ("broken", "before", "before failed"),
        ("broken", "after", "after failed"),
    ]


def test_dialogue_and_shared_llm_work_with_team_judge() -> None:
    case = next(case for case in load_cases() if case.id == "A1")
    response = {
        "questions": [],
        "critical_details": {detail.id: "stated" for detail in case.critical},
        "code_score": 1,
        "code_reason": "Пример ответа судьи.",
    }
    llm = FakeLLM(["```python\nprint(1)\n```", json.dumps(response)])
    agent = Agent(llm, "Промпт", [])
    agent.send(case.prompt)

    result = evaluate_dialogue(llm, case, agent.history, model="fake", config="bare")

    assert result.code_score == 1
    judge_request = llm.calls[1]
    schema = judge_request.json_schema
    assert schema is not None
    assert schema["type"] == "object"
    assert json.loads(judge_request.messages[1]["content"])["dialogue"] == agent.history
