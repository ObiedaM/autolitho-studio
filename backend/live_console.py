"""Thread-safe Live Terminal & Command Console event bus for AutoLitho Studio.

Captures real SSH commands, Synopsys S-Litho headless invocations, GitHub OpenILT
PyTorch iteration logs, and Agentic AI step decisions, and streams them live to
the UI terminal drawer via Server-Sent Events (SSE).
"""

from __future__ import annotations

import collections
import queue
import threading
import time
from typing import Deque, Dict, Iterator, List


class LiveConsoleBus:
    def __init__(self, max_lines: int = 400):
        self._lock = threading.Lock()
        self._history: Deque[Dict[str, str]] = collections.deque(maxlen=max_lines)
        self._subscribers: List[queue.Queue] = []

    def emit(self, channel: str, message: str, level: str = "info") -> None:
        entry = {
            "ts": time.strftime("%H:%M:%S"),
            "channel": channel.upper(),
            "level": level,
            "msg": str(message),
        }
        with self._lock:
            self._history.append(entry)
            dead: List[queue.Queue] = []
            for q in self._subscribers:
                try:
                    q.put_nowait(entry)
                except queue.Full:
                    dead.append(q)
            for q in dead:
                if q in self._subscribers:
                    self._subscribers.remove(q)

    def recent(self, limit: int = 120) -> List[Dict[str, str]]:
        with self._lock:
            return list(self._history)[-limit:]

    def clear(self) -> None:
        with self._lock:
            self._history.clear()

    def subscribe(self) -> Iterator[Dict[str, str]]:
        q: queue.Queue = queue.Queue(maxsize=256)
        with self._lock:
            snapshot = list(self._history)[-60:]
            self._subscribers.append(q)
        try:
            for item in snapshot:
                yield item
            while True:
                try:
                    item = q.get(timeout=15.0)
                    yield item
                except queue.Empty:
                    yield {"ts": time.strftime("%H:%M:%S"), "channel": "KEEPALIVE", "level": "debug", "msg": ""}
        finally:
            with self._lock:
                if q in self._subscribers:
                    self._subscribers.remove(q)


console_bus = LiveConsoleBus()
