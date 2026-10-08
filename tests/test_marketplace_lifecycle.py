"""
marketplace/lifecycle.py: every allowed service-request transition works and
every other one is rejected.
"""

import itertools

import pytest

from marketplace.lifecycle import (
    ACCEPTED, CANCELLED, COMPLETED, OPEN, REQUESTED, STATUSES, InvalidTransition, transition_request,
)

ALLOWED = {
    (OPEN, REQUESTED),
    (OPEN, CANCELLED),
    (REQUESTED, ACCEPTED),
    (REQUESTED, OPEN),
    (REQUESTED, CANCELLED),
    (ACCEPTED, COMPLETED),
    (ACCEPTED, CANCELLED),
}
INVALID = sorted(set(itertools.product(STATUSES, STATUSES)) - ALLOWED)


@pytest.mark.parametrize(("current", "next_status"), sorted(ALLOWED))
def test_allowed_transition_returns_next_status(current, next_status):
    assert transition_request(current, next_status) == next_status


@pytest.mark.parametrize(("current", "next_status"), INVALID)
def test_every_other_transition_is_rejected(current, next_status):
    with pytest.raises(InvalidTransition):
        transition_request(current, next_status)


def test_worker_decline_reopens_request():
    assert transition_request(REQUESTED, OPEN) == OPEN


@pytest.mark.parametrize(("current", "next_status"), [("OPEN", "DONE"), ("PENDING", "OPEN"), ("open", "REQUESTED"), (None, OPEN)])
def test_unknown_statuses_are_rejected(current, next_status):
    with pytest.raises(InvalidTransition):
        transition_request(current, next_status)


def test_terminal_statuses_have_no_way_out():
    for terminal in (COMPLETED, CANCELLED):
        for next_status in STATUSES:
            with pytest.raises(InvalidTransition):
                transition_request(terminal, next_status)
