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
