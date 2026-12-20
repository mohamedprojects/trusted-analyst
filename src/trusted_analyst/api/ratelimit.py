"""Rate limiter (per client key, sliding window, bounded memory).

Assumptions, by design for the demo deployment:
* Single process: state lives in memory, so with N uvicorn workers each worker enforces its own
  limit (and `/metrics` counters are per worker too). Run one worker, or move to Redis.
* Behind the Streamlit UI every browser user shares the UI server's IP, so they share one bucket.
* IPv6 clients are keyed by their /64 so a single host cannot rotate through its address block.
"""

from __future__ import annotations

import ipaddress
import threading
import time
from collections import OrderedDict, deque
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

MAX_TRACKED_CLIENTS = 10_000


def client_key(host: str | None) -> str:
    if not host:
        return "unknown"
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return host
    if isinstance(ip, ipaddress.IPv6Address):
        return str(ipaddress.ip_network(f"{ip}/64", strict=False))
    return str(ip)


class RateLimiter:
    def __init__(
        self,
        limit: int,
        window_s: float,
        clock: Callable[[], float] = time.monotonic,
        max_clients: int = MAX_TRACKED_CLIENTS,
    ) -> None:
        self._limit = limit
        self._window = window_s
        self._clock = clock
        self._max_clients = max_clients
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()  # LRU: oldest first
        self._lock = threading.Lock()

    def check(self, key: str) -> tuple[bool, float]:
        """Record a hit. Returns (allowed, retry_after_seconds). O(1) amortised."""
        now = self._clock()
        with self._lock:
            hits = self._hits.get(key)
            if hits is None:
                hits = self._hits[key] = deque()
                while len(self._hits) > self._max_clients:
                    self._hits.popitem(last=False)  # evict least recently seen client
            else:
                self._hits.move_to_end(key)
            while hits and now - hits[0] >= self._window:
                hits.popleft()
            if len(hits) >= self._limit:
                return False, max(self._window - (now - hits[0]), 0.0)
            hits.append(now)
            return True, 0.0
