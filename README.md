# agent

Минимальный агент, который пишет код по просьбе пользователя, и скил «спрашивай, а не додумывай». Со скилом агент не пишет код, пока не уточнит важные детали, и при этом не задаёт лишних вопросов. Насколько скил помогает, проверяем автоматически на наборе тест-кейсов и на разных моделях.

## Установка и проверки

Нужен Python 3.11 или новее.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest
ruff check .
```

Автоматическим тестам хватает подменённых клиентов. Ключ OpenRouter для них не нужен.

Проверку типов во всём проекте можно запустить отдельно.

```bash
python -m mypy agent skills evals tests
```

## Ручной диалог

Скопируйте образец в `.env` и заполните `OPENROUTER_API_KEY`. Затем экспортируйте переменную и запустите агент, подставив идентификатор модели OpenRouter вместо `provider/model`.

```bash
cp .env.example .env
# Заполните OPENROUTER_API_KEY в .env перед запуском
set -a
source ./.env
set +a
agent --config bare --model provider/model --trace
agent --config prompt_only --model provider/model --trace
agent --config clarification --model provider/model --trace
```

Можно также запустить `python -m agent`. Для выхода введите `/exit` или нажмите Ctrl+D. Флаг `--trace` показывает события, время и токены текущего хода. Кэш по умолчанию хранится в `evals/cache/`. Его можно отключить флагом `--no-cache`.

Для варианта `clarification` нужна модель с поддержкой структурированных ответов по JSON Schema. Свой YAML можно передать как `--config путь/к/файлу.yaml`. Настройка инструментов описана в [документации агента](docs/orchestration.md#инструменты).

Документация в [docs/](docs/README.md), начинать с [docs/architecture.md](docs/architecture.md).

Первая версия документации лежит в ветке `archive/v1-docs` в папке `deprecated/`.
