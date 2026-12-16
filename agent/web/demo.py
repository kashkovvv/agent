"""Fixed offline examples. Only model responses are scripted, hooks run normally."""

import json
from time import sleep

from agent.llm import FakeLLM
from agent.types import LLMResponse, Message

PROMPTS = {
    "clarification": "Напиши функцию для экспорта отчёта.",
    "review": "Проведи ревью функции среднего значения. Она должна возвращать 0 для пустого списка.\n\n```python\ndef mean(values):\n    return sum(values) / len(values)\n```",
    "testing": "Напиши тесты на pytest для функции clamp. Границы включительные.\n\n```python\ndef clamp(x, low, high):\n    return min(max(x, low), high)\n```",
}
QUESTIONS = ["В каком формате сохранить отчёт?", "Какие данные поступают на вход?"]
OUTPUT = {
    "clarification": """### Экспорт отчёта

Для демонстрации возьмём список словарей и CSV. Столбцы определяются по первой записи.

```python
import csv

def export_report(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as file:
        if rows:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
```

Пустой список создаёт пустой файл. У записей должен быть одинаковый набор ключей.""",
    "review": """### Деление на ноль в `mean`

В строке 2 пустой список приводит к `ZeroDivisionError`. По контракту ожидается ноль.

```python
def mean(values):
    return sum(values) / len(values) if values else 0
```

| Вход | Результат исходной функции | Ожидание |
| --- | --- | --- |
| `[]` | ZeroDivisionError | 0 |
| `[2, 4]` | 3 | 3 |

Статический разбор. Код не запускался.""",
    "testing": """### Проверка границ

Сохраните проверки в `test_clamp.py`, а функцию в `limits.py`.

```python
import pytest
from limits import clamp

@pytest.mark.parametrize("x, expected", [
    (-1, 0), (0, 0), (5, 5), (10, 10), (11, 10)
])
def test_clamp(x, expected):
    assert clamp(x, 0, 10) == expected
```

Команда для запуска — `python -m pytest -q`. Тесты не запускались.""",
}


def client(example: str) -> FakeLLM:
    def respond(messages: list[Message]) -> LLMResponse:
        sleep(0.65)
        if len(messages) == 2 and messages[1]["content"].startswith('{"request":'):
            context = json.loads(messages[1]["content"])
            details = []
            if example == "clarification" and not context.get("asked"):
                details = [
                    {
                        "key": str(i),
                        "question": question,
                        "description": question,
                        "assumption": value,
                        "impact": 3,
                        "answer_cost": 1,
                        "rework": 2,
                        "security": False,
                        "status": "open",
                    }
                    for i, (question, value) in enumerate(
                        zip(QUESTIONS, ["CSV", "Список словарей"], strict=True)
                    )
                ]
            text = json.dumps(
                {
                    "intent": "task",
                    "summary": PROMPTS[example],
                    "details": details,
                    "stop_questions": False,
                }
            )
        else:
            text = OUTPUT[example]
        return LLMResponse(text, usage=None)

    return FakeLLM(respond)
