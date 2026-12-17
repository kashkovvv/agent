"""One-shot notifications from a run's worker thread to all SSE subscribers."""

import asyncio
from threading import Lock


class RunUpdates:
    def __init__(self) -> None:
        self._lock = Lock()
        self._revision = 0
        self._waiters: dict[asyncio.Event, asyncio.AbstractEventLoop] = {}

    def revision(self) -> int:
        with self._lock:
            return self._revision

    def changed(self) -> None:
        with self._lock:
            self._revision += 1
            if not self._waiters:
                return
            waiters, self._waiters = self._waiters, {}
        for event, loop in waiters.items():
            try:
                loop.call_soon_threadsafe(event.set)
            except RuntimeError:
                # The subscriber's HTTP loop has already shut down.
                if not loop.is_closed():
                    raise

    async def after(self, seen: int) -> None:
        event = asyncio.Event()
        loop = asyncio.get_running_loop()
        with self._lock:
            if self._revision != seen:
                return
            self._waiters[event] = loop
        try:
            await event.wait()
        finally:
            # Disconnecting or cancelling a stream must not retain its event loop.
            with self._lock:
                self._waiters.pop(event, None)
