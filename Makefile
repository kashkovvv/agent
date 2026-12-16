.PHONY: dev web-test
dev:
	npm --prefix web run build
	.venv/bin/python -m agent.web $(ARGS)

web-test:
	npm --prefix web run build
	npm --prefix web test
