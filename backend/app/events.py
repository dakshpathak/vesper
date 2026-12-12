"""In-process pub/sub that powers the live dashboard.

Publishers (tools, call sessions) never block: a slow dashboard just misses events
and re-syncs from the next snapshot, instead of slowing down a live call.
"""

import asyncio
import contextlib
import time
from collections.abc import AsyncIterator
from typing import Any


class EventBus:
    def __init__(self, queue_size: int = 200) -> None:
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._queue_size = queue_size
        self.dropped = 0

    def publish(self, event: dict[str, Any]) -> None:
        event = {"ts": round(time.time(), 3), **event}
        for queue in list(self._subscribers):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                self.dropped += 1

    @contextlib.asynccontextmanager
    async def subscribe(self) -> AsyncIterator[asyncio.Queue[dict[str, Any]]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(self._queue_size)
        self._subscribers.add(queue)
        try:
            yield queue
        finally:
            self._subscribers.discard(queue)

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)


class LiveCalls:
    """Tracks calls in progress, for the dashboard snapshot."""

    def __init__(self) -> None:
        self._calls: dict[str, dict[str, Any]] = {}

    def start(self, session_id: str) -> None:
        self._calls[session_id] = {"session_id": session_id, "started": time.time(),
                                   "turns": 0, "last": ""}

    def update(self, session_id: str, last: str) -> None:
        if call := self._calls.get(session_id):
            call["turns"] += 1
            call["last"] = last[:140]

    def end(self, session_id: str) -> None:
        self._calls.pop(session_id, None)

    def snapshot(self) -> list[dict[str, Any]]:
        return list(self._calls.values())
