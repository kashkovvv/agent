import csv
import json

from agent.llm import FakeLLM
from agent.types import LLMResponse, Usage
from evals import run

CODE = "```python\ndef reverse(s): return s[::-1]\n```"
VERDICT = json.dumps(
    {
        "questions": [{"text": "Как назвать функцию?", "needed": False, "critical_ids": []}],
        "critical_details": {},
        "code_score": 1,
        "code_reason": "Строка разворачивается.",
    }
)


def test_cli_runs_matrix_and_saves_results(tmp_path, monkeypatch, capsys):
    def reply(messages):
        text = CODE if len(messages) > 2 else "Как назвать функцию?"
        return LLMResponse(text, Usage(10, 2))

    clients = {
        "agent": FakeLLM(reply),
        "sim": FakeLLM(lambda _: LLMResponse("Решай сам.", Usage(3, 1))),
        "judge": FakeLLM(lambda _: LLMResponse(VERDICT, Usage(8, 3))),
    }
    monkeypatch.setattr(run, "OpenAICompatLLM", clients.__getitem__)
    monkeypatch.chdir(tmp_path)
    assert (
        run.main(
            [
                "--models",
                "agent",
                "--judge-model",
                "judge",
                "--simulator-model",
                "sim",
                "--configs",
                "bare",
                "prompt_only",
                "--cases",
                "D1",
                "--repeats",
                "2",
                "--no-cache",
            ]
        )
        == 0
    )

    (directory,) = (tmp_path / "evals/results").iterdir()
    records = [json.loads(line) for line in (directory / "runs.jsonl").read_text().splitlines()]
    assert [(r["config"], r["repeat"]) for r in records] == [
        ("bare", 1),
        ("bare", 2),
        ("prompt_only", 1),
        ("prompt_only", 2),
    ]
    for record in records:
        assert record["case_id"] == "D1"
        assert [m["role"] for m in record["dialogue"]] == ["user", "assistant", "user", "assistant"]
        assert record["dialogue"][-1]["content"] == CODE
        assert (record["input_tokens"], record["output_tokens"]) == (31, 8)
        assert len(record["trace"]) == 4
        assert record["seconds"] >= 0
    with (directory / "summary.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [(r["config"], float(r["code_score"])) for r in rows] == [
        ("bare", 1),
        ("prompt_only", 1),
    ]
    assert "false_ask_rate" in capsys.readouterr().out


def test_question_limit_allows_one_final_answer():
    case = next(case for case in run.load_cases() if case.id == "D1")
    agent = FakeLLM(["А?\nБ?\nВ?\nГ?\nД?", "Ещё вопрос?"])
    _, record = run.run_case(
        case,
        run.load_config("bare"),
        "agent",
        agent,
        FakeLLM([]),
        FakeLLM([VERDICT]),
    )
    assert record["dialogue"][-2]["content"] == run.LIMIT_REPLY
    assert len(agent.calls) == 2


def test_runner_routes_analysis_to_dedicated_aicrew_model(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    models = {
        "writer": FakeLLM([CODE]),
        "reader": FakeLLM(['{"intent":"task","summary":"Развернуть строку","details":[],"stop_questions":false}']),
        "judge": FakeLLM([VERDICT]),
    }
    monkeypatch.setattr(run, "AICrewLLM", models.__getitem__)
    assert (
        run.main(
            [
                "--provider",
                "aicrew",
                "--models",
                "writer",
                "--analysis-model",
                "reader",
                "--judge-model",
                "judge",
                "--configs",
                "clarification",
                "--cases",
                "D1",
                "--no-cache",
            ]
        )
        == 0
    )
    (directory,) = (tmp_path / "evals/results").iterdir()
    row = json.loads((directory / "runs.jsonl").read_text())
    assert row["analysis_model"] == "reader"
    assert row["provider"] == "aicrew"
    assert row["trace"][0]["data"]["role"] == "skill"
    assert models["reader"].calls[0].json_schema is not None
    assert models["writer"].calls[0].json_schema is None


def test_runner_keeps_generation_separate_from_analysis_without_reasoning(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    models = {
        "writer": FakeLLM([CODE]),
        "judge": FakeLLM([VERDICT]),
    }
    analyst = FakeLLM(['{"intent":"task","summary":"Развернуть строку","details":[],"stop_questions":false}'])

    def client(name, *, disable_reasoning=False):
        if disable_reasoning:
            assert name == "writer"
            return analyst
        return models[name]

    monkeypatch.setattr(run, "OpenAICompatLLM", client)
    assert (
        run.main(
            [
                "--models",
                "writer",
                "--analysis-no-reasoning",
                "--configs",
                "clarification",
                "--judge-model",
                "judge",
                "--cases",
                "D1",
            ]
        )
        == 0
    )
    (directory,) = (tmp_path / "evals/results").iterdir()
    row = json.loads((directory / "runs.jsonl").read_text())
    assert row["analysis_model"] == "writer"
    assert row["analysis_no_reasoning"] is True
    assert analyst.calls[0].json_schema is not None
    assert models["writer"].calls[0].json_schema is None
    assert len(list((tmp_path / "evals/cache/analysis-no-reasoning").glob("*.json"))) == 1
