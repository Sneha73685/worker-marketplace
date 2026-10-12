"""
marketplace/security.py

Process-local abuse controls and safe security logging for the marketplace
(docs/marketplace.md, "Abuse controls" and "Loopback, Host and logging").
No Flask routes here: marketplace/routes.py and demo/app.py apply these.

Everything kept in memory here -- rate-limit windows, the per-customer
worker-request count, decline cooldowns -- belongs to ONE process: it is
empty again after a restart and is not shared between processes. These are
local-development safeguards, not durable quotas; a shared deployment needs
a shared limiter store (a later milestone). Durable quotas (open and daily
service requests, recommendation runs, live sessions) are counted from the
database instead, in marketplace/routes.py and marketplace/auth.py.

Logging never includes a password, request body, cookie, session token,
phone number or exception message: only an event name, the request ID, the
endpoint and route template, the HTTP method and, for failures, the
exception class and its stack frames (code locations, never values).
"""

from __future__ import annotations

import ipaddress
import json
import logging
import os
import re
import threading
import time
import traceback
import uuid
from collections import OrderedDict, deque
from contextlib import contextmanager

SECURITY_LOGGER = logging.getLogger("marketplace.security")
ERROR_LOGGER = logging.getLogger("marketplace.errors")

REQUEST_ID_HEADER = "X-Request-ID"

# ---------------------------------------------------------------------------
# Limits (docs/marketplace.md, "Abuse controls")
# ---------------------------------------------------------------------------

LOGIN_FAILURE_WINDOW_SECONDS = 15 * 60
LOGIN_FAILURES_PER_PHONE_AND_IP = 5
LOGIN_FAILURES_PER_IP = 20
SIGNUP_WINDOW_SECONDS = 60 * 60
SIGNUPS_PER_IP = 5
WORKER_REQUEST_WINDOW_SECONDS = 24 * 60 * 60
WORKER_REQUESTS_PER_CUSTOMER = 20
DECLINE_COOLDOWN_SECONDS = 24 * 60 * 60

# Concurrent password hashes (scrypt costs ~32 MiB each) and how long a
# request waits for a slot before it is refused with 503.
HASH_CONCURRENCY = min(4, os.cpu_count() or 1)
HASH_SLOT_WAIT_SECONDS = 1.0
HASH_BUSY_RETRY_AFTER_SECONDS = 1

# Bound on the keys one in-memory store keeps, so a flood of distinct keys
# (e.g. random phones) cannot grow memory without limit: expired entries are
# pruned first, then the least recently used keys are dropped.
MAX_TRACKED_KEYS = 10_000


def monotonic() -> float:
    """The clock every in-memory window reads (tests replace it)."""
    return time.monotonic()


class SlidingWindowLimiter:
    """At most `limit` recorded events per key within `window_seconds`.
    Thread-safe; process-local."""

    def __init__(self, *, limit: int, window_seconds: float, max_keys: int = MAX_TRACKED_KEYS):
        self.limit, self.window, self.max_keys = limit, window_seconds, max_keys
        self._events: OrderedDict[object, deque] = OrderedDict()
        self._lock = threading.Lock()

    def _live(self, key, now: float) -> deque | None:
        events = self._events.get(key)
        if events is None:
            return None
        while events and events[0] <= now - self.window:
            events.popleft()
        if not events:
            del self._events[key]
            return None
        return events

    def _retry_after(self, events: deque | None, now: float) -> int:
        if events is None or len(events) < self.limit:
            return 0
        # The moment enough of the oldest events have left the window.
        return max(1, int(events[len(events) - self.limit] + self.window - now + 0.999))

    def retry_after(self, key, *, now: float | None = None) -> int:
        """Seconds until one more event is allowed for `key`; 0 if it is now."""
        now = monotonic() if now is None else now
        with self._lock:
            return self._retry_after(self._live(key, now), now)

    def try_acquire(self, key, *, now: float | None = None) -> int:
        """Record one event for `key` if the limit allows it (0), else
        record nothing and return the seconds until it would be allowed."""
        now = monotonic() if now is None else now
        with self._lock:
            events = self._live(key, now)
            wait = self._retry_after(events, now)
            if wait:
                return wait
            if events is None:
                self._make_room(now)
                events = self._events[key] = deque()
            self._events.move_to_end(key)
            events.append(now)
            return 0

    def release(self, key) -> None:
        """Undo the most recent event recorded for `key` (an attempt that
        turned out not to count)."""
        with self._lock:
            events = self._events.get(key)
            if events:
                events.pop()
                if not events:
                    del self._events[key]

    def clear(self, key) -> None:
        with self._lock:
            self._events.pop(key, None)

    def _make_room(self, now: float) -> None:
        if len(self._events) < self.max_keys:
            return
        for key in list(self._events):
            self._live(key, now)
        while len(self._events) >= self.max_keys:
            self._events.popitem(last=False)


class DeclineCooldowns:
    """When each (request, worker) pair was last declined; that worker
    cannot be requested again for that request until the cooldown passes.
    Thread-safe; process-local (empty after a restart)."""

    def __init__(self, *, seconds: float = DECLINE_COOLDOWN_SECONDS, max_entries: int = MAX_TRACKED_KEYS):
        self.seconds, self.max_entries = seconds, max_entries
        self._declined: OrderedDict[tuple[str, str], float] = OrderedDict()
        self._lock = threading.Lock()

    def record(self, request_id: str, worker_id: str, *, now: float | None = None) -> None:
        now = monotonic() if now is None else now
        with self._lock:
            if len(self._declined) >= self.max_entries:
                for pair, at in list(self._declined.items()):
                    if at <= now - self.seconds:
                        del self._declined[pair]
                while len(self._declined) >= self.max_entries:
                    self._declined.popitem(last=False)
            self._declined[(request_id, worker_id)] = now
            self._declined.move_to_end((request_id, worker_id))

    def retry_after(self, request_id: str, worker_id: str, *, now: float | None = None) -> int:
        now = monotonic() if now is None else now
        with self._lock:
            at = self._declined.get((request_id, worker_id))
            if at is None:
                return 0
            if at <= now - self.seconds:
                del self._declined[(request_id, worker_id)]
                return 0
            return max(1, int(at + self.seconds - now + 0.999))


class HashCapacityExceeded(Exception):
    """No password-hashing slot became free within HASH_SLOT_WAIT_SECONDS."""


class SecurityState:
    """All process-local abuse-control state, replaced as a whole by
    reset_state() (tests)."""

    def __init__(self):
        self.login_phone_ip = SlidingWindowLimiter(
            limit=LOGIN_FAILURES_PER_PHONE_AND_IP, window_seconds=LOGIN_FAILURE_WINDOW_SECONDS,
        )
        self.login_ip = SlidingWindowLimiter(limit=LOGIN_FAILURES_PER_IP, window_seconds=LOGIN_FAILURE_WINDOW_SECONDS)
        self.signup_ip = SlidingWindowLimiter(limit=SIGNUPS_PER_IP, window_seconds=SIGNUP_WINDOW_SECONDS)
        self.worker_requests = SlidingWindowLimiter(
            limit=WORKER_REQUESTS_PER_CUSTOMER, window_seconds=WORKER_REQUEST_WINDOW_SECONDS,
        )
        self.decline_cooldowns = DeclineCooldowns()
        self.hash_slots = threading.BoundedSemaphore(HASH_CONCURRENCY)


STATE = SecurityState()


def reset_state() -> None:
    """Forget every in-memory window, count and cooldown (tests only)."""
    global STATE
    STATE = SecurityState()


@contextmanager
def hash_slot():
    """Hold one of the HASH_CONCURRENCY password-hashing slots, waiting at
    most HASH_SLOT_WAIT_SECONDS for one (else HashCapacityExceeded). The
    slot is released however the block exits."""
    slots = STATE.hash_slots
    if not slots.acquire(timeout=HASH_SLOT_WAIT_SECONDS):
        raise HashCapacityExceeded()
    try:
        yield
    finally:
        slots.release()


# ---------------------------------------------------------------------------
# Host and loopback checks (applied app-wide by demo/app.py)
# ---------------------------------------------------------------------------

ALLOWED_HOSTNAMES = ("localhost", "127.0.0.1", "[::1]")
_HOST = re.compile(r"(?P<name>localhost|127\.0\.0\.1|\[::1\])(?::(?P<port>[0-9]{1,5}))?")


def is_allowed_host(host) -> bool:
    """Whether a Host header names this machine's loopback interface:
    localhost, 127.0.0.1 or [::1] (IPv6 in brackets), optionally with a
    port from 1 to 65535. Hostnames compare case-insensitively; anything
    else -- other names, a trailing dot, userinfo, a bare ::1, an empty or
    missing header -- is refused."""
    if not isinstance(host, str):
        return False
    match = _HOST.fullmatch(host.lower())
    if match is None:
        return False
    port = match["port"]
    return port is None or (port[0] != "0" and 1 <= int(port) <= 65535)


def is_loopback_address(address) -> bool:
    """Whether a client address is loopback: 127.0.0.0/8, ::1, or an
    IPv4-mapped IPv6 loopback (::ffff:127.x.x.x). Anything unparsable is
    not."""
    if not isinstance(address, str):
        return False
    try:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_loopback


# ---------------------------------------------------------------------------
# JSON shape
# ---------------------------------------------------------------------------

def nesting_exceeds(value, max_depth: int) -> bool:
    """Whether `value` nests objects/arrays more than `max_depth` deep (the
    top-level object counts as 1). Iterative, so any depth is safe."""
    stack = [(value, 1)]
    while stack:
        item, depth = stack.pop()
        if isinstance(item, (dict, list)):
            if depth > max_depth:
                return True
            children = item.values() if isinstance(item, dict) else item
            stack.extend((child, depth + 1) for child in children)
    return False


# ---------------------------------------------------------------------------
# Safe logging
# ---------------------------------------------------------------------------

def request_id() -> str | None:
    """This request's ID (generated once per request), or None outside one."""
    from flask import g, has_request_context

    if not has_request_context():
        return None
    if "_mp_request_id" not in g:
        g._mp_request_id = uuid.uuid4().hex
    return g._mp_request_id


def _request_fields() -> dict:
    from flask import has_request_context, request

    if not has_request_context():
        return {}
    return {
        "request_id": request_id(),
        "method": request.method,
        "endpoint": request.endpoint,
        "route": request.url_rule.rule if request.url_rule is not None else None,
    }


# Extra fields a security event may carry: fixed, non-sensitive values only.
_EVENT_FIELDS = frozenset({"reason", "limit", "retry_after", "status"})


def log_security_event(event: str, **fields) -> None:
    """One structured line on the marketplace.security logger. Only the
    request's ID, method, endpoint and route template are added, plus the
    fixed fields in _EVENT_FIELDS -- never a body, phone, cookie or token."""
    unknown = set(fields) - _EVENT_FIELDS
    if unknown:
        raise ValueError(f"unsupported security log field(s) {sorted(unknown)}")
    record = {"category": "security", "event": event, **_request_fields(), **fields}
    SECURITY_LOGGER.warning("security_event %s", json.dumps(record, sort_keys=True))


def log_unexpected_exception(exc: BaseException, *, category: str) -> None:
    """One structured error line, with the exception class and its stack
    frames, for a failure answered with a generic 500. The exception's
    message and arguments are left out: they can carry user input."""
    record = {"category": category, "event": "unexpected_exception", "exception": type(exc).__name__,
              **_request_fields()}
    frames = "".join(traceback.format_list(traceback.extract_tb(exc.__traceback__)))
    ERROR_LOGGER.error("unexpected_exception %s\n%s", json.dumps(record, sort_keys=True), frames.rstrip())
