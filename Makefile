.PHONY: dev web-test
dev:
	npm --prefix web run build
	.venv/bin/python -m agent.web $(ARGS)

web-test:
	npm --prefix web run build
	npm --prefix web test

.PHONY: check auto
check:
	.venv/bin/python -m pytest -q -rs
	.venv/bin/python -m ruff check .
	.venv/bin/python -m mypy agent evals skills tests

auto:
	.venv/bin/python -m agent --config auto --provider aicrew --model nemo-fast --trace $(ARGS)
