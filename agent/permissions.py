"""Approval state belongs to one agent bound to one workspace."""

from dataclasses import dataclass, field
from typing import Literal

Decision = Literal["once", "session", "deny"]


def parse_answer(text: str) -> Decision | None:
    value = text.strip().casefold()
    if value in {"да", "д", "yes", "y"}:
        return "once"
    if value in {"нет", "н", "no", "n"}:
        return "deny"
    if value in {"сессия", "session"}:
        return "session"
    return None


@dataclass
class Permissions:
    grants: set[str] = field(default_factory=set)
    blocked: set[tuple[str, str]] = field(default_factory=set)

    def permit(self, action: str, risk: str, target: str) -> bool:
        from agent.progress import observer

        key = ("file" if risk in {"write", "repair"} else risk, target)
        if key in self.blocked:
            return False
        if action in self.grants and risk != "repair":
            return True
        handler = getattr(observer.get(), "approve", None)
        decision = handler(action, target) if handler else False
        if decision == "session" and risk != "repair":
            self.grants.add(action)
            return True
        if decision is True or decision == "once":
            return True
        self.blocked.add(key)
        return False

    def reset(self) -> None:
        self.grants.clear()
        self.blocked.clear()
