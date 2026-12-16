import json

import pytest

from agent.config import build_agent, load_config
from agent.llm import FakeLLM
from agent.types import Turn
from evals.case_loader import load_cases
from evals.user_sim import LIMIT_REPLY, UserSimulator
from skills.clarification.analyze import SCHEMA, analyze

CODE = "```python\npass\n```"


def detail(topic, **overrides):
    return {
        "description": topic,
        "question": f"{topic}?",
        "assumption": f"Выбран {topic}",
        "impact": 3,
        "rework": 2,
        "answer_cost": 1,
        "security": False,
        "status": "open",
        "key": topic,
        **overrides,
    }


def analysis(*details, summary="Задача", stop=False, intent="task"):
    return json.dumps(
        {"intent": intent, "summary": summary, "details": details, "stop_questions": stop}
    )


def build(responses, **options):
    config = load_config("clarification")
    config.skills[0].options.update(options)
    llm = FakeLLM(responses)
    return build_agent(config, llm), llm


@pytest.mark.parametrize(
    "invalid",
    [
        "not-json",
        "{}",
        analysis(detail("Тип", impact=True)),
        analysis(detail("Язык", security=1)),
        analysis(detail("Тип", question=" ")),
        analysis(detail("Тип", status="unknown")),
        analysis(detail("Тип", key=" ")),
        analysis(intent="confirm"),
        analysis(intent="unknown"),
        analysis(detail("Тип"), intent="chat"),
    ],
)
def test_analysis_retries_once(invalid):
    llm = FakeLLM([invalid, analysis()])
    turn = Turn(history=[], user_text="Запрос", llm_client=llm, notes=[], state={}, trace=[])
    result = analyze(turn, "Запрос")
    assert result.details == []
    assert [call.json_schema for call in llm.calls] == [SCHEMA, SCHEMA]
    assert len(llm.calls[1].messages) > len(llm.calls[0].messages)


def test_analysis_failure_is_reported_through_agent():
    agent, llm = build(["bad", "bad", CODE])
    assert agent.send("Запрос") == CODE
    assert len(llm.calls) == 3
    assert any(e.status == "error" and "two attempts" in e.data["error"] for e in agent.trace)


@pytest.mark.parametrize("case", load_cases(), ids=lambda c: c.id)
def test_configured_dialogue_on_case(case):
    # Supply the analyzer's expected classifications; this exercises dialogue mechanics.
    remaining = [detail(d.question) for d in case.critical]
    responses = []
    exchanges = []
    answers = []
    for start in range(0, len(remaining), 3):
        responses.append(analysis(*remaining[start:]))
        batch = remaining[start : start + 3]
        exchanges.append("\n".join(f"{i}. {d['question']}" for i, d in enumerate(batch, 1)))
        answers.append("\n".join(d.answer for d in case.critical[start : start + 3]))
    # The simulator declines the whole batch that reaches its five-question limit.
    unanswered = remaining[3:] if len(remaining) == 5 else []
    agent, llm = build([*responses, analysis(*unanswered, stop=bool(unanswered)), CODE])
    simulator = UserSimulator(case, FakeLLM(answers))
    reply = agent.send(case.prompt)
    for expected in exchanges:
        assert reply == expected
        answer = simulator.reply(reply)
        assert answer is not None
        reply = agent.send(answer)
    assert reply.startswith(CODE)
    for item in unanswered:
        assert item["assumption"] in reply
    assert simulator.reply(reply) is None
    assert case.expected_questions.min <= simulator.questions <= case.expected_questions.max
    assert not any(e.status == "error" for e in agent.trace)
    assert case.prompt in llm.calls[-1].messages[1]["content"]


def test_partial_delegation_and_budget_become_concrete_assumptions():
    first = detail("Язык", assumption="Python")
    second = detail("Формат", assumption="JSON")
    agent, llm = build(
        [
            analysis(first),
            analysis(dict(first, status="delegated"), second),
            analysis(dict(first, status="delegated"), detail("Числа", assumption="Целые числа")),
            CODE,
        ],
        max_total=2,
    )
    assert agent.send("Экспорт") == "1. Язык?"
    assert agent.send("Решай сам") == "1. Формат?"
    reply = agent.send("CSV")
    assert reply == CODE + "\n\nДопущения\n- Python\n- Целые числа"
    prompt = llm.calls[-1].messages[0]["content"]
    assert all(text in prompt for text in ("Python", "Целые числа"))
    assert llm.calls[-1].messages[-1] == {"role": "user", "content": "CSV"}
    context = json.loads(llm.calls[-2].messages[1]["content"])
    assert context["request"] == "Экспорт"
    assert [m["content"] for m in context["history"]] == [
        "1. Язык?",
        "Решай сам",
        "1. Формат?",
        "CSV",
    ]


def test_stop_questions_and_keep_existing_assumptions():
    item = detail("Язык", assumption="Python")
    final = CODE + "\n\n**Допущения:**\n- Python"
    agent, _ = build([analysis(item), analysis(item, stop=True), final], confirm_summary=True)
    assert agent.send("Задача") == "1. Язык?"
    assert agent.send(LIMIT_REPLY) == final


@pytest.mark.parametrize("confirmation", ["Да", "Поправка: Java"])
def test_summary_once_and_corrections(confirmation):
    responses = [analysis(detail("Язык")), analysis(summary="Решение на Python")]
    if confirmation != "Да":
        responses.append(analysis(summary="Решение на Java"))
    else:
        responses.append(analysis(intent="confirm"))
    agent, llm = build([*responses, CODE], confirm_summary=True)
    assert agent.send("Реши") == "1. Язык?"
    assert agent.send("Python") == "Решение на Python\n\nВсё верно?"
    assert agent.send(confirmation) == CODE
    assert confirmation == llm.calls[-1].messages[-1]["content"]
    assert not any(e.status == "error" for e in agent.trace)


def test_no_confirmation_for_clear_request_or_reuse_of_old_budget():
    agent, _ = build([analysis(), CODE, analysis(detail("Тип"))], confirm_summary=True)
    assert agent.send("Ясно") == CODE
    assert agent.send("Новая задача") == "1. Тип?"


def test_simulator_limit_history_and_code_take_precedence():
    case = load_cases()[0]
    llm = FakeLLM(["Python", "Не принципиально, решай сам"])
    sim = UserSimulator(case, llm)
    assert sim.reply("Какой язык?  ") == "Python"
    assert sim.reply("Это `x`?\nИмя?") == "Не принципиально, решай сам"
    assert "Python" in [m["content"] for m in llm.calls[-1].messages]
    context = json.loads(llm.calls[0].messages[1]["content"])
    assert case.critical[0].answer in context["answers"].values()
    assert "check" not in context
    assert sim.reply("Описание\n4?\n5?") == LIMIT_REPLY
    assert sim.reply("6?") == LIMIT_REPLY
    assert sim.reply("Ещё вопрос?\n" + CODE) is None
    assert sim.reply("Привет") is None
    assert len(llm.calls) == 2


def test_partial_assumptions_section_keeps_extra_choices_and_repairs_omission():
    first = detail("Порядок", assumption="По возрастанию")
    second = detail("Копия", assumption="Вернуть новый список")
    final = (
        "```text\nДопущения\n- Вернуть новый список\n```\n\n"
        "### Допущения\n- **По возрастанию**.\n- Имя функции выбрано самостоятельно.\n"
        "### Пример\nВернуть новый список"
    )
    agent, _ = build([analysis(first, second, stop=True), final])
    assert agent.send("Сортировка") == final.replace(
        "### Допущения\n", "### Допущения\n- Вернуть новый список\n"
    )


def test_invalid_fast_analysis_goes_to_primary_model_once():
    primary = FakeLLM([analysis(), CODE])
    fast = FakeLLM(["bad JSON"])
    agent = build_agent("clarification", primary, skill_llm_client=fast)

    assert agent.send("Напиши код") == CODE
    assert len(fast.calls) == 1
    assert len(primary.calls) == 2
    assert primary.calls[0].json_schema == SCHEMA
    assert primary.calls[1].json_schema is None
    assert any(event.data.get("decision") == "fallback" for event in agent.trace)


def test_language_followup_keeps_topic_after_completed_answer():
    topic = "Вопрос о равенстве P и NP"
    question = detail("На Lean нужна формулировка P = NP или определения классов")
    agent, llm = build(
        [
            analysis(summary=topic),
            "Это открытая проблема.",
            analysis(question),
            analysis(summary="Сформулировать P = NP на Lean"),
            CODE,
        ]
    )
    agent.send("solve p=np")
    assert agent.send("На lean напиши код") == "1. " + question["question"]
    assert agent.send("Формулировка") == CODE
    for index in (2, 3):
        context = json.loads(llm.calls[index].messages[1]["content"])
        assert context["previous_task"] == topic
        assert context["request"] == "На lean напиши код"
        assert context["history"][0]["content"] == "solve p=np"
    assert "P = NP на Lean" in llm.calls[-1].messages[0]["content"]


def test_new_topic_replaces_previous_summary():
    agent, llm = build(
        [
            analysis(summary="Сортировка"),
            CODE,
            analysis(summary="Парсер CSV"),
            CODE,
            analysis(summary="Парсер CSV на Go"),
            CODE,
        ]
    )
    agent.send("Отсортируй список")
    agent.send("Новая задача. Напиши парсер CSV")
    agent.send("Теперь на Go")
    assert json.loads(llm.calls[4].messages[1]["content"])["previous_task"] == "Парсер CSV"
    assert "Сортировка" not in llm.calls[5].messages[0]["content"]


def test_inline_code_in_assumption_does_not_duplicate_alphabet():
    alphabet = "Алфавит — строчные латинские буквы 'a'..'z'"
    item = detail("Алфавит", assumption=alphabet, status="delegated")
    reply = "### Допущения\n- Алфавит — строчные латинские буквы `'a'..'z'`."
    agent, _ = build([analysis(item), reply])
    assert agent.send("Напиши суффиксный автомат") == reply
    assert agent.trace[-1].data["changed"] is False


def test_equivalent_assumptions_are_added_once_without_merging_distinct_code():
    items = [
        detail("Тип", key=value, assumption=value, status="delegated")
        for value in ("Тип — `int`", "Тип — **int**.", "Тип — int*")
    ]
    agent, _ = build([analysis(*items), CODE])
    assert agent.send("Пример") == CODE + "\n\nДопущения\n- Тип — `int`\n- Тип — int*"


@pytest.mark.parametrize(
    ("task", "summary"),
    [
        ("Напиши сортировку через стд сорт", "Сортировка на C++ через std::sort"),
        ("Добавь маршрут FastAPI", "Добавить маршрут на Python"),
    ],
)
def test_inferred_constraints_reach_generator(task, summary):
    agent, llm = build([analysis(summary=summary), CODE])
    assert agent.send(task) == CODE
    assert summary in llm.calls[-1].messages[0]["content"]
    assert task in llm.calls[0].messages[1]["content"]


def test_repeated_question_after_request_for_opinion_is_skipped():
    agent, llm = build(
        [
            analysis(detail("Какой язык")),
            analysis(detail("КАКОЙ  язык ", assumption="Python", status="delegated")),
            CODE,
        ]
    )
    assert agent.send("Напиши сортировку") == "1. Какой язык?"
    assert agent.send("А ты как думаешь?") == CODE + "\n\nДопущения\n- Python"
    assert "объясни выбор" in llm.calls[-1].messages[0]["content"]


def test_duplicate_questions_do_not_displace_new_details():
    language = detail("Язык")
    agent, _ = build([analysis(language, language), analysis(language, detail("Формат"))])
    assert agent.send("Напиши экспорт") == "1. Язык?"
    assert agent.send("Python") == "1. Формат?"


def test_language_conflict_and_security_questions_remain_visible():
    conflict = detail("Как совместить Python и std::sort")
    access = detail("Кому доступен результат", security=True)
    agent, _ = build([analysis(conflict), analysis(access), analysis(access)])
    assert agent.send("Сделай на Python через std::sort") == "1. Как совместить Python и std::sort?"
    assert agent.send("C++") == "1. Кому доступен результат?"
    assert agent.send("А ты как думаешь?") == "1. Кому доступен результат?"


def test_small_talk_does_not_consume_questions_or_replace_task():
    chat = analysis(intent="chat", summary="Спасибо, всё хорошо!")
    agent, llm = build([chat, analysis(detail("Язык")), chat, analysis(), CODE], max_total=1)
    assert agent.send("How is your day?") == "Спасибо, всё хорошо!"
    assert agent.send("Напиши сортировку") == "1. Язык?"
    assert agent.send("Как настроение?") == "Спасибо, всё хорошо!"
    assert agent.send("C++") == CODE
    context = json.loads(llm.calls[3].messages[1]["content"])
    assert context["request"] == "Напиши сортировку"
    assert context["asked"] == {"язык": "Язык?"}


@pytest.mark.parametrize("answer", ["Все", "Всё!"])
def test_all_listed_operations_survive_rephrased_question(answer):
    topic = "Какие операции должен поддерживать суффиксный автомат"
    original = detail(
        topic + " (построение, проверка подстроки, подсчёт вхождений)", key="operations"
    )
    repeated = detail("Что реализовать", key="operations", assumption="Только построение")
    agent, llm = build(
        [
            analysis(original),
            analysis(repeated, summary="Построение, проверка подстроки, подсчёт вхождений"),
            CODE,
        ]
    )
    assert "построение" in agent.send("Напиши суффиксный автомат на C++")
    assert agent.send(answer) == CODE
    prompt = llm.calls[-1].messages[0]["content"]
    assert "подсчёт вхождений" in prompt and "Только построение" not in prompt
    assert answer == llm.calls[-1].messages[-1]["content"]


def test_all_preserves_unrelated_and_security_questions():
    item = detail("Какие операции (поиск, сортировка)", key="ops")
    access = detail("Какие именно операции", security=True)
    agent, _ = build(
        [
            analysis(item),
            analysis(detail("Какие именно операции", key="ops"), detail("Формат"), access),
        ]
    )
    assert agent.send("Напиши программу").startswith("1. Какие операции")
    assert agent.send("Все") == "1. Формат?\n2. Какие именно операции?"


def test_security_question_only_once_per_turn():
    access = detail("Кому доступен файл", security=True)
    agent, _ = build([analysis(access, access), analysis(access)])
    assert agent.send("Сделай экспорт") == "1. Кому доступен файл?"
    assert agent.send("Не знаю") == "1. Кому доступен файл?"


def test_all_does_not_confirm_mutually_exclusive_options():
    choice = detail("Какие форматы нужны (ровно один из CSV, JSON, XML)")
    agent, _ = build(
        [
            analysis(choice),
            analysis(detail("Какие форматы нужны", key=choice["key"], status="conflict")),
        ]
    )
    agent.send("Сделай экспорт")
    assert agent.send("Все") == "1. Какие форматы нужны?"


def test_switch_tasks_mid_round_resets_budget_and_question_keys():
    target = detail("Назначение", key="target")
    agent, llm = build(
        [
            analysis(target),
            analysis(target, intent="new_task", summary="Сменить проект"),
            analysis(summary="Новый проект"),
            CODE,
        ],
        max_total=1,
    )
    assert agent.send("Начни первый проект") == "1. Назначение?"
    assert agent.send("Отмени, нужен новый проект") == "1. Назначение?"
    assert agent.send("Учебный") == CODE
    assert (
        json.loads(llm.calls[2].messages[1]["content"])["request"] == "Отмени, нужен новый проект"
    )


def test_partial_answer_preserves_only_missing_decision():
    agent, llm = build(
        [
            analysis(detail("Куда отправлять", key="target"), detail("Когда", key="time")),
            analysis(
                detail("В какое время", key="time", status="unanswered"),
                detail("Какой адрес", key="target"),
            ),
            analysis(summary="Отправить в архив в полдень"),
            CODE,
        ]
    )
    assert agent.send("Запланируй отправку") == "1. Куда отправлять?\n2. Когда?"
    assert agent.send("В архив") == "1. В какое время?"
    assert agent.send("В полдень") == CODE
    assert "архив" in llm.calls[-1].messages[0]["content"]


def test_duplicate_wording_with_distinct_keys_costs_one_question():
    agent, _ = build(
        [
            analysis(
                detail("Адрес", key="destination"), detail("Адрес", key="target"), detail("Когда")
            )
        ],
        max_questions=2,
    )
    assert agent.send("Отправка") == "1. Адрес?\n2. Когда?"


def test_delegation_applies_only_to_selected_decision():
    agent, _ = build(
        [
            analysis(detail("Адрес"), detail("Формат")),
            analysis(detail("Формат", status="delegated", assumption="CSV")),
            CODE,
        ]
    )
    assert agent.send("Экспорт") == "1. Адрес?\n2. Формат?"
    assert agent.send("Локальная папка, формат подбери") == CODE + "\n\nДопущения\n- CSV"


def test_resolved_decision_survives_completion_until_new_task():
    item = detail("destination")
    answer = dict(item, status="resolved", question="", assumption="")
    agent, _ = build(
        [
            analysis(item),
            analysis(answer, item),
            CODE,
            analysis(item),
            CODE,
            analysis(item, intent="new_task"),
        ]
    )
    assert agent.send("Собери отчёт").endswith("?")
    assert agent.send("В файл") == CODE
    assert agent.send("Добавь график") == CODE
    assert agent.send("Теперь другой отчёт").endswith("?")


def test_same_unanswered_question_does_not_loop():
    item = detail("destination")
    agent, _ = build([analysis(item), analysis(dict(item, status="unanswered")), CODE])
    agent.send("Экспорт")
    assert agent.send("Пропусти").startswith(CODE)


def test_unconfirmed_permissions_not_appended_as_assumptions():
    agent, _ = build([analysis(detail("access", security=True), stop=True), CODE])
    assert agent.send("Без вопросов") == CODE


@pytest.mark.parametrize("options", [{"max_total": False}, {"max_questions": -1}, {"typo": 1}])
def test_bad_options_rejected(options):
    with pytest.raises(ValueError):
        build([], **options)


def test_assumptions_ignore_label_separator_and_terminal_punctuation():
    item = detail("Тип", status="delegated", assumption="Тип — int")
    reply = "## Допущения\n- **Тип**: `int`;"
    agent, _ = build([analysis(item), reply])
    assert agent.send("Сделай") == reply
