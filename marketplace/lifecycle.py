"""
marketplace/lifecycle.py

The service-request lifecycle (docs/marketplace.md). `transition_request`
is the one place a status change is decided; nothing else may set
`service_request.status` to an arbitrary value.

    OPEN ──▶ REQUESTED ──▶ ACCEPTED ──▶ COMPLETED
      ▲          │
      └──────────┘  (worker declines: the request is open again)
    OPEN | REQUESTED | ACCEPTED ──▶ CANCELLED
"""

OPEN = "OPEN"
REQUESTED = "REQUESTED"
ACCEPTED = "ACCEPTED"
COMPLETED = "COMPLETED"
CANCELLED = "CANCELLED"

STATUSES = (OPEN, REQUESTED, ACCEPTED, COMPLETED, CANCELLED)

ALLOWED_TRANSITIONS = {
    OPEN: frozenset({REQUESTED, CANCELLED}),
    REQUESTED: frozenset({ACCEPTED, OPEN, CANCELLED}),
    ACCEPTED: frozenset({COMPLETED, CANCELLED}),
    COMPLETED: frozenset(),
    CANCELLED: frozenset(),
}


class InvalidTransition(ValueError):
    """A status change the lifecycle does not allow."""


def transition_request(current_status: str, next_status: str) -> str:
    """Return `next_status` if moving there from `current_status` is
    allowed; raise InvalidTransition otherwise (including unknown statuses
    and staying in the same status)."""
    if current_status not in ALLOWED_TRANSITIONS:
        raise InvalidTransition(f"unknown current status {current_status!r}")
    if next_status not in ALLOWED_TRANSITIONS:
        raise InvalidTransition(f"unknown next status {next_status!r}")
    if next_status not in ALLOWED_TRANSITIONS[current_status]:
        raise InvalidTransition(f"cannot move a request from {current_status} to {next_status}")
    return next_status
