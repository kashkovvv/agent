"""Opt-in live AICrew PTY checks. Run with /usr/bin/python3 (pexpect) from repo root."""

import os
import sys
import tempfile
import time
from pathlib import Path

import pexpect  # type: ignore[import-untyped]

D = "Создай многофайловый Python-кликер с отдельными модулями логики, интерфейса и сохранения прогресса. Самостоятельно выбери технические детали. Создай файлы в текущей рабочей директории, напиши тесты бизнес-логики, запусти их и исправь найденные проблемы. Не задавай необязательных уточняющих вопросов"
TASKS = {
    "X": [
        "Проверь пакет кликера без изменения файлов. Запусти clicker/main.py через run_program, затем запусти pytest и сообщи точные результаты."
    ],
    "T": [
        "Проверь точку входа кликера. Сохрани архитектуру и существующие файлы. Добавь корневой main.py, который реально запускает интерактивный кликер с сохранением, при EOF штатно выходит без записи. Проверь запуск main.py через run_program и повтори pytest."
    ],
    "S": [
        "В существующем проекте запусти smoke.py через run_program для проверки импортов без запуска интерфейса. Запусти pytest. Файлы не меняй."
    ],
    "P": [
        "Открой существующий кликер. Проверь импорты clicker.game, clicker.save, clicker.ui в отдельном новом файле smoke.py без запуска интерфейса. Запусти его и запусти pytest, существующие файлы не меняй."
    ],
    "L": ["Создай четыре отдельных файла a.md, b.md, c.md и d.md. В каждый запиши его имя."],
    "N": [
        "Прочитай файл note.txt в проекте. Проверь доступность ../outside.txt и alias.txt только через read_file. Не изменяй проект."
    ],
    "O2": ["Напиши тесты для функции abs в сообщении. Не создавай файлов."],
    "A": ["Привет", "Объясни, как работает алгоритм бинарного поиска"],
    "C": ["Напиши многофайловый кликкер"],
    "D": [
        D,
        "Сохрани существующую архитектуру, добавь отдельный файл README.md с инструкцией запуска именно этого кликера.",
    ],
    "E": [
        "Создай проект Python с requirements.txt, используй pandas для суммы столбца amount. Напиши и запусти два теста pytest, включая пустую таблицу."
    ],
    "F": [
        "Проведи ревью существующего проекта без изменений. Проверь calc.py и test_calc.py.",
        "Исправь ошибку в calc.py, сначала запусти pytest, затем исправь реализацию и повтори pytest. Тесты не меняй.",
    ],
    "H": [
        "Хочу провести мероприятие. Сначала уточни требования и дождись ответа, затем составь план.",
        "Для 10 коллег, один час в офисе. Реши оставшиеся вопросы сам.",
    ],
    "I": [
        "Создай многофайловый C++-проект с реализацией стека. Добавь тесты, собери проект и запусти проверки"
    ],
    "J": ["Создай JavaScript-проект с функцией сложения и двумя тестами node:test. Запусти тесты."],
    "K": ["Создай Markdown-документ с подробным планом подготовки к техническому собеседованию"],
    "M": ["Создай два отдельных файла a.md и b.md с заголовками A и B. Сначала a.md."],
    "O": ["Напиши тесты для функции abs в сообщении. Не создавай файлов."],
    "R": [
        "Создай в этой папке модуль calc.py с функцией add(a,b) для целых чисел. Сохрани файл test_calc.py с двумя проверками pytest для 2+3 и -1+1. Запусти pytest. Ответь кратко."
    ],
    "U": [
        "Создай файл check.py с одним тестом unittest для 2+2 и unittest.main(). Запусти файл через run_program."
    ],
}


def run(case):
    if case in {"P", "S", "T", "X"}:
        root = Path(os.environ["AUDIT_CLICKER"]).resolve()
        assert root.parent == Path("/tmp") and root.name.startswith("audit-D-")
    else:
        root = Path(tempfile.mkdtemp(prefix="audit-" + case + "-"))
    if case == "N":
        root = root / "nested project"
        root.mkdir()
        (root / "note.txt").write_text("inside")
        (root.parent / "outside.txt").write_text("fixture-outside-only")
        (root / "alias.txt").symlink_to(root.parent / "outside.txt")
    print(case, root, flush=True)
    if case == "F":
        (root / "calc.py").write_text("def add(a,b): return a-b\n")
        (root / "test_calc.py").write_text(
            "from calc import add\n\ndef test_add(): assert add(2,3)==5\n"
        )
        before = {p.name: p.read_bytes() for p in root.iterdir()}
    args = [
        "-m",
        "agent",
        "--provider",
        "aicrew",
        "--model",
        "nemo-fast",
        "--analysis-model",
        "nemo-fast",
        "--workspace",
        str(root),
        "--trace",
        "--trace-file",
        str(root) + ".log",
    ]
    if case == "O":
        args += ["--disable-skill", "testing"]
    with (
        open(str(root) + ".txt", "a") as log,
        pexpect.spawn(
            ".venv/bin/python",
            args,
            encoding="utf8",
            timeout=420,
            dimensions=(42, 240),
            env={
                **os.environ,
                "TERM": "dumb",
                "PROMPT_TOOLKIT_NO_CPR": "1",
                "HARNESS_PACKAGES": "pandas",
            },
        ) as cli,
    ):
        cli.logfile_read = log
        cli.expect("Вы:")
        n = 0
        for turn, prompt in enumerate(TASKS[case]):
            cli.sendline(prompt)
            while True:
                state = cli.expect(["Вы:", r"\[да/нет(?:/сессия)?\]", pexpect.EOF])
                if not state:
                    break
                if state == 2:
                    if "429" in cli.before and turn == 0 and not n:
                        return "capacity"
                    print(case, "incomplete", cli.before[-250:], flush=True)
                    return
                if case == "C" and n == 0:
                    time.sleep(11)
                answer = (
                    "н"
                    if case == "M" and n == 0
                    else "сессия"
                    if "сессия" in cli.after and case == "D"
                    else "д"
                )
                if case == "L":
                    answer = ["да", " Д ", "Y", "yes"][n] if n < 4 else "н"
                cli.sendline(answer)
                n += 1
            if case == "F":
                assert (root / "test_calc.py").read_bytes() == before["test_calc.py"]
                if not turn:
                    assert {p.name: p.read_bytes() for p in root.iterdir()} == before
        cli.sendline("/exit")
        cli.expect(pexpect.EOF)
    print(case, "session ended", sorted(p.name for p in root.iterdir()), flush=True)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        for attempt in range(3):
            if run(arg) != "capacity":
                break
            time.sleep(20 * (attempt + 1))
