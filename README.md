# agent

Минимальный агент, который пишет код по просьбе пользователя, и скил «спрашивай, а не додумывай». Со скилом агент не пишет код, пока не уточнит важные детали, и при этом не задаёт лишних вопросов. Насколько скил помогает, проверяем автоматически на наборе тест-кейсов и на разных моделях.

## Установка и проверки

Нужен Python 3.11 или новее. Если окружение `.venv` уже есть, пропустите первую команду.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest
python -m ruff check .
```

Автоматическим тестам ключ и доступ к OpenRouter не нужны.

## Ручной диалог

Создайте `.env` из `.env.example`, если его ещё нет. Запишите свой ключ в строку `OPENROUTER_API_KEY=...`, затем загрузите переменную в текущий терминал.

```bash
[ -f .env ] || cp .env.example .env
# Впишите ключ в .env перед следующей командой.
set -a
source ./.env
set +a
```

Передайте идентификатор одной модели OpenRouter во все три команды, чтобы сравнить варианты на одинаковом запросе.

```bash
MODEL='nvidia/nemotron-3.5-super-vl:free'
python -m agent --config bare --model "$MODEL" --trace --no-cache
python -m agent --config prompt_only --model "$MODEL" --trace --no-cache
python -m agent --config clarification --model "$MODEL" --trace --no-cache
```

После установки можно использовать команду `agent` вместо `python -m agent`. Для выхода из диалога введите `/exit` или нажмите Ctrl+D. Флаг `--trace` показывает события, время и токены текущего хода. По умолчанию ответы кэшируются в `evals/cache/`. Флаг `--no-cache` отключает чтение и запись, а `--cache-dir` меняет каталог.

Для `clarification` нужна модель с поддержкой структурированных ответов по JSON Schema. Можно передать путь к своему YAML в `--config`. Параметры инструментов и рабочей папки описаны в [документации агента](docs/orchestration.md#инструменты).

Документация в [docs/](docs/README.md), начинать с [docs/architecture.md](docs/architecture.md).

Первая версия документации лежит в ветке `archive/v1-docs` в папке `deprecated/`.
