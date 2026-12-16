"""Optional per-execution observer. No request or response bodies in stage events."""

from contextvars import ContextVar
from typing import Protocol


class Observer(Protocol):
    def stage(self, kind: str, name: str, phase: str) -> None: ...
    def token(self, text: str) -> None: ...


observer: ContextVar[Observer | None] = ContextVar("observer", default=None)


def stage(kind: str, name: str, phase: str = "") -> None:
    if listener := observer.get():
        listener.stage(kind, name, phase)


def stopped() -> bool:
    return bool(getattr(observer.get(), "cancelled", False))
