"""Lightweight code quality skills that use the main model's tool loop."""

from agent.types import Continue, Skill, Turn


def _source_note(turn: Turn) -> str:
    if "read_file" in turn.tools:
        return "Изучи присланный код или прочитай указанные файлы через read_file."
    return "Если вместо кода указан только путь, попроси прислать код или включить чтение файлов."


class TestingSkill(Skill):
    name = "testing"

    def before(self, turn: Turn) -> Continue:
        turn.notes.extend(
            [
                _source_note(turn),
                (
                    "Подготовь воспроизводимые тесты для указанного кода. Учитывай язык и тестовый "
                    "фреймворк проекта. Проверь обычный случай, границы и ошибочный ввод, где применимо. "
                    "Сравнивай с ожидаемым поведением из требований. Не меняй реализацию ради теста. "
                    "Приведи команду запуска и раздели результаты выполнения и ожидаемые результаты."
                ),
            ]
        )
        if "run_python" in turn.tools:
            turn.notes.append(
                "Для самодостаточного Python-кода выполни проверки через run_python. "
                "Сообщи об ошибках и непройденных проверках по фактическому выводу."
            )
        else:
            turn.notes.append("Запуск недоступен. Явно укажи, что тесты не запускались.")
        if "write_file" in turn.tools:
            turn.notes.append("Сохраняй тесты только по просьбе пользователя и в отдельном файле.")
        return Continue()


class ReviewSkill(Skill):
    name = "review"

    def before(self, turn: Turn) -> Continue:
        turn.notes.extend(
            [
                _source_note(turn),
                (
                    "Проведи ревью кода без изменения файлов и запуска команд. Сначала перечисли "
                    "конкретные ошибки по убыванию серьёзности. Для каждой приведи место в коде, "
                    "условия воспроизведения, последствия, минимальное исправление и регрессионный тест. "
                    "Отделяй подтверждённые дефекты от предположений. Если дефектов не видно, "
                    "скажи об этом и укажи, что осталось непроверенным."
                ),
            ]
        )
        return Continue()
