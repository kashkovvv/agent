"""One independent browser operation must not mask another's failure."""

import pytest

from agent.results import outcome
from agent.types import Event


def tool(name, alias=None, *, status="ok", result=None):
    data = {}
    if alias:
        data["browser_target"] = alias
    if result:
        data["outcome"] = result
    return Event(kind="tool", name=name, status=status, data=data)


@pytest.mark.parametrize(
    "later",
    [
        tool("browser_screenshot", "guide"),
        tool("browser_read", "faq"),
        tool("read_file"),
        tool("browser_read"),
    ],
)
def test_other_action_alias_or_unknown_alias_cannot_hide_error(later):
    failed = tool("browser_read", "guide", status="error")
    state, reply = outcome([failed, later], "Готово")
    assert state == "partial" and "Чтение страницы (guide): не выполнено" in reply


@pytest.mark.parametrize("reason", ["error", "denied"])
def test_successful_retry_of_same_action_and_target_clears_failure(reason):
    failed = tool("browser_read", "guide", status="error", result=reason)
    ok = tool("browser_read", "guide")
    assert outcome([failed, ok], "Готово") == ("done", "Готово")


def test_malformed_call_without_resolved_alias_is_not_recovered_by_any_target():
    failed = tool("browser_screenshot", status="error")
    state, reply = outcome([failed, tool("browser_screenshot", "guide")], "Готово")
    assert state == "partial" and "Снимок страницы: не выполнено" in reply


def test_unrelated_file_denial_still_counts_after_successful_browser_retry():
    events = [
        tool("write_file", status="error", result="denied"),
        tool("browser_read", "guide", status="error"),
        tool("browser_read", "guide"),
    ]
    state, reply = outcome(events, "Готово")
    assert state == "partial" and "Действие отклонено" in reply


def test_failed_read_followed_by_successful_read_elsewhere_stays_partial(tmp_path, monkeypatch):
    """Use the real dispatcher and trusted alias metadata, not synthetic trace records."""
    import json

    from agent import browser
    from agent.config import build_agent, load_config
    from agent.llm import FakeLLM
    from agent.progress import observer
    from agent.types import LLMResponse

    monkeypatch.setenv(
        "HARNESS_BROWSER_URLS",
        '{"manual":"https://example.com/guide","faq":"https://example.com/faq"}',
    )
    monkeypatch.setattr(browser, "_binary", lambda: tmp_path / "unused")

    def fetch(dest):
        if dest.path == "/guide":
            raise ValueError("Synthetic provider failure")
        return {"mime": "text/plain", "body": "FAQ"}

    monkeypatch.setattr(browser, "_fetch", fetch)
    monkeypatch.setattr(browser, "_render", lambda page, *_args, **_kw: page)
    responses = [
        LLMResponse(
            "",
            tool_calls=[
                {
                    "id": f"req-{alias}",
                    "type": "function",
                    "function": {
                        "name": "browser_read",
                        "arguments": json.dumps({"target": alias}),
                    },
                }
            ],
        )
        for alias in ("manual", "faq")
    ]
    cfg = load_config("auto")
    cfg.available = []
    cfg.tools = ["browser_read"]
    agent = build_agent(cfg, FakeLLM([*responses, "Готово"]), workspace=tmp_path)

    class Allow:
        def stage(self, *args):
            pass

        def token(self, text):
            pass

        def approve(self, action, target):
            return "once"

    token = observer.set(Allow())
    try:
        reply = agent.send("Прочитай manual и faq.")
    finally:
        observer.reset(token)
    actual = [e for e in agent.trace if e.name == "browser_read"]
    assert [(e.data.get("browser_target"), e.status) for e in actual] == [
        ("manual", "error"),
        ("faq", "ok"),
    ]
    assert agent.outcome == "partial" and "Чтение страницы (manual): не выполнено" in reply
