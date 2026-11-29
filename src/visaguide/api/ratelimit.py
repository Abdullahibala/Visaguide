"""Abuse protection for a public demo that spends real money per request.

Two layers, because each covers the other's weakness:

1. RateLimiter, a per-client sliding window (N per minute, M per day). Stops one user
   or script from hammering the API. Weakness: an attacker can rotate IP addresses.
2. DailyBudget, a global cap on today's generation cost in USD. However many IPs are
   used, spending stops at the cap until midnight UTC. This is what actually protects
   the API key.

Both are in memory: simple, no extra service. Trade-off: the state resets on restart
and is per instance, so the deployment runs a single instance. At larger scale they
would move to Redis or a similar shared store.

Clocks are injectable so the tests can move time forward instead of sleeping.
"""

import ipaddress
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable
from datetime import UTC, datetime


class RateLimiter:
    def __init__(self, per_minute: int, per_day: int,
                 clock: Callable[[], float] = time.monotonic):
        self.windows = ((60.0, per_minute), (86_400.0, per_day))
        self.clock = clock
        self.hits: dict[str, deque[float]] = defaultdict(deque)
        self.lock = threading.Lock()  # FastAPI runs sync endpoints in a thread pool

    def check(self, key: str) -> tuple[bool, int]:
        """Record a request from `key` if allowed. Returns (allowed, retry_after_seconds)."""
        now = self.clock()
        with self.lock:
            q = self.hits[key]
            longest = max(w for w, _ in self.windows)
            while q and now - q[0] >= longest:  # forget hits older than the longest window
                q.popleft()
            for window, limit in self.windows:
                in_window = [t for t in q if now - t < window]
                if len(in_window) >= limit:
                    return False, int(window - (now - in_window[0])) + 1
            q.append(now)
            return True, 0


def rate_key(ip: str) -> str:
    """The key a client is rate-limited under. An IPv6 user typically controls a whole
    /64 (2^64 addresses), so per-address limits would be trivial to rotate around."""
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return ip
    if addr.version == 4:
        return str(addr)
    if addr.ipv4_mapped is not None:        # ::ffff:203.0.113.7 is an IPv4 client
        return str(addr.ipv4_mapped)
    return str(ipaddress.ip_network(f"{addr}/64", strict=False))


class DailyBudget:
    """Global daily spending cap with reservations.

    Checking "spent < limit" before a request and charging after it lets many
    concurrent requests all pass the check, overshooting the cap. Instead each request
    reserves its worst-case cost up front (`reserve`) and `settle`s with the actual
    cost when it ends. An unknown actual cost (failure, unpriced fallback model) is
    charged at the reserved worst case, so gaps err towards stopping early."""

    def __init__(self, limit_usd: float,
                 today: Callable[[], str] = lambda: datetime.now(UTC).date().isoformat()):
        self.limit = limit_usd
        self.today = today
        self.day = today()
        self.spent = 0.0
        self.reserved = 0.0
        self.lock = threading.Lock()

    def _roll(self) -> None:
        if self.today() != self.day:
            self.day, self.spent = self.today(), 0.0   # in-flight reservations carry over

    def available(self) -> bool:
        with self.lock:
            self._roll()
            return self.spent + self.reserved < self.limit

    def reserve(self, usd: float) -> bool:
        """Hold `usd` for a request if it fits under today's cap."""
        with self.lock:
            self._roll()
            if self.spent + self.reserved + usd > self.limit:
                return False
            self.reserved += usd
            return True

    def settle(self, reserved_usd: float, actual_usd: float | None) -> float:
        """Release a reservation and charge the actual cost (worst case if unknown).
        Returns the amount charged."""
        charged = reserved_usd if actual_usd is None else actual_usd
        with self.lock:
            self._roll()
            self.reserved = max(0.0, self.reserved - reserved_usd)
            self.spent += charged
        return charged

    def add(self, usd: float | None) -> None:
        """Charge without a reservation (offline use and tests)."""
        with self.lock:
            self._roll()
            self.spent += usd or 0.0

    def status(self) -> dict:
        with self.lock:
            self._roll()
            return {"day": self.day, "spent_usd": round(self.spent, 4),
                    "reserved_usd": round(self.reserved, 4), "limit_usd": self.limit}
