"""
marketplace/outcomes.py

Marketplace M6's read-only outcome report (docs/marketplace.md, "Outcome
report"): descriptive statistics of recommendation sets and the worker
requests made from them, grouped by the recommendation set's model_version.

    python -m marketplace.outcomes --db-path instance/marketplace.db

The database is opened with SQLite's read-only URI mode (`mode=ro`) and
`PRAGMA query_only`; nothing here initializes, migrates or writes it.
Standard library only: no research package, no Flask, and not even
marketplace.db (whose init_db would create the schema). Prints JSON to
stdout; an unreadable or non-marketplace database exits with status 2 and a
fixed message on stderr; any other failure exits with status 1 and a fixed
"internal error" message, never a traceback or partial output. All queries
share one read transaction (one snapshot). The output holds counts, rates
and model_version strings only -- no IDs, names, phones, descriptions or
scores.

Definitions (every rate is null when its denominator is 0):

  recommendation set          one stored recommendation_set row.
  empty set                   a set with no stored recommendation rows
                              (with the current recommender, exactly the
                              sets whose candidate_count is 0).
  attempt                     one worker_requested event: one assignment of
                              one worker to one request. A request declined
                              and reassigned, or the same worker requested
                              twice, gives separate attempts.
  attributed attempt          an attempt whose recommendation_set_id names a
                              set; it belongs to that set's model_version.
                              Attempts with no set are reported apart.
  on-list / off-list          an attributed attempt with a recommended_rank
                              (the worker was in the set) / without one.
  attempt state               exactly one of, from the events linked to the
                              attempt by worker_request_event_id:
    awaiting_response           no acceptance, no ending yet;
    accepted_in_progress        accepted, not yet completed or cancelled;
    declined                    declined (never accepted);
    completed                   accepted, then completed;
    cancelled_before_acceptance cancelled by the customer while REQUESTED;
    cancelled_after_acceptance  accepted, then cancelled while ACCEPTED;
    inconsistent                event combinations the lifecycle cannot
                                produce (e.g. declined after accepted);
                                counted, and excluded from every rate.
  accepted                    accepted_in_progress + completed +
                              cancelled_after_acceptance (attempts that
                              reached ACCEPTED). Accepted and declined are
                              therefore mutually exclusive.

  Rates over attempts (denominator: the bucket's attempts, unresolved ones
  INCLUDED, inconsistent excluded):
    acceptance_rate    = accepted / attempts
    decline_rate       = declined / attempts
    completion_rate    = completed / attempts
    cancellation_rate  = (cancelled_before_acceptance
                          + cancelled_after_acceptance) / attempts
  An attempt still awaiting a response or in progress counts in the
  denominator and in no numerator: it is neither a failure nor a success
  yet, so each rate is the share reached SO FAR (a lower bound on the
  eventual rate). `unresolved` reports how many such attempts there are.

  Per model_version:
    recommendation_sets                         sets with that model_version
    empty_set_share                             empty sets / sets
    candidate_count                             min, max, mean, median (always
                                                a float) and
                                                {value: sets} histogram
    service_requests                            distinct requests with >= 1 set
    service_requests_with_partial_history       those with no `created` event
    worker_request_attempts                     attempts attributed to its sets
    attempts_per_recommendation_set             attempts / sets (ALL sets,
                                                empty ones included; a set
                                                may have several attempts,
                                                so this is not a probability)
    share_of_recommendation_sets_with_attempt   sets with >= 1 attributed
                                                attempt / sets
    requested_rank_distribution                 {rank: on-list attempts}
    off_list_share                              off-list attempts / attempts
    outcomes                                    attempt outcomes, all ranks
    outcomes_by_rank                            the same per rank, plus
                                                "off_list"

  Invalid attempt link: an outcome event whose worker_request_event_id does
  not name a worker_requested event of the same request and worker
  (malformed history; the application never writes one). Counted in
  totals.outcome_events_with_invalid_attempt_link and attributed to no
  attempt, model version or rank. Separate from `inconsistent` attempts,
  which are valid links in a combination the lifecycle cannot produce.

  Partial history: a request with no `created` event was created before the
  ledger existed (Marketplace M6). Its earlier events are unknown and never
  reconstructed; outcomes of attempts made before the ledger have no
  worker_request_event_id and are counted as outcome_events_without_attempt.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

REPORT_FORMAT = "marketplace-outcomes/1"
REQUIRED_TABLES = ("service_request", "recommendation_set", "recommendation")
EVENT_TABLE = "service_request_event"

AWAITING_RESPONSE = "awaiting_response"
ACCEPTED_IN_PROGRESS = "accepted_in_progress"
DECLINED = "declined"
COMPLETED = "completed"
CANCELLED_BEFORE_ACCEPTANCE = "cancelled_before_acceptance"
CANCELLED_AFTER_ACCEPTANCE = "cancelled_after_acceptance"
INCONSISTENT = "inconsistent"
ATTEMPT_STATES = (
    AWAITING_RESPONSE, ACCEPTED_IN_PROGRESS, DECLINED, COMPLETED, CANCELLED_BEFORE_ACCEPTANCE,
    CANCELLED_AFTER_ACCEPTANCE,
)
ENDING_EVENTS = ("declined", "completed", "cancelled")
OFF_LIST = "off_list"

LIMITATIONS = (
    "The serving policy is deterministic: the stored ranking is the only one a request could receive, so every "
    "logged propensity is 0 or 1.",
    "There is no randomized exposure and no impression log: a stored recommendation set is not proof that the "
    "customer viewed every (or any) recommended worker.",
    "Attribution uses the request's latest stored recommendation set at the moment a worker was requested, not "
    "proof of the exact set the customer had on screen.",
    "These are descriptive rates, not causal estimates of ranking quality, and do not show that one model_version "
    "is better than another.",
    "IPS, SNIPS and doubly robust estimates are not supported by this data as collected.",
    "Requests created before the event ledger existed (Marketplace M6) have partial history; it is never "
    "reconstructed.",
)


class ReportError(Exception):
    """A database the report cannot read. The message is fixed text, safe to print."""


def open_read_only(db_path) -> sqlite3.Connection:
    """The existing file at `db_path`, opened read-only (`mode=ro`): SQLite
    neither creates nor writes it, and query_only refuses writes as well."""
    path = Path(db_path)
    if not path.is_file():
        raise ReportError("no database file at the given path")
    conn = sqlite3.connect(f"file:{quote(str(path.resolve()))}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA query_only = ON")
    except BaseException:
        conn.close()
        raise
    return conn


def _tables(conn: sqlite3.Connection) -> set:
    return {row["name"] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def attempt_state(events: list) -> str:
    """The one state of an attempt, from its linked events (dicts with
    event_type and from_status)."""
    types = [event["event_type"] for event in events]
    acceptances = types.count("accepted")
    endings = [event for event in events if event["event_type"] in ENDING_EVENTS]
    if acceptances > 1 or len(endings) > 1:
        return INCONSISTENT
    accepted = acceptances == 1
    if not endings:
        return ACCEPTED_IN_PROGRESS if accepted else AWAITING_RESPONSE
    ending = endings[0]
    if ending["event_type"] == "declined":
        return INCONSISTENT if accepted else DECLINED
    if ending["event_type"] == "completed":
        return COMPLETED if accepted else INCONSISTENT
    # cancelled: its from_status must agree with whether it was accepted.
    if ending["from_status"] == "ACCEPTED":
        return CANCELLED_AFTER_ACCEPTANCE if accepted else INCONSISTENT
    return INCONSISTENT if accepted else CANCELLED_BEFORE_ACCEPTANCE


def outcome_summary(states: list) -> dict:
    """Counts and rates for one bucket of attempt states (definitions in
    the module docstring)."""
    counts = Counter(states)
    attempts = sum(counts[state] for state in ATTEMPT_STATES)
    accepted = counts[ACCEPTED_IN_PROGRESS] + counts[COMPLETED] + counts[CANCELLED_AFTER_ACCEPTANCE]
    cancelled = counts[CANCELLED_BEFORE_ACCEPTANCE] + counts[CANCELLED_AFTER_ACCEPTANCE]
    return {
        "attempts": attempts,
        **{state: counts[state] for state in ATTEMPT_STATES},
        "accepted": accepted,
        "unresolved": counts[AWAITING_RESPONSE] + counts[ACCEPTED_IN_PROGRESS],
        "inconsistent_excluded": counts[INCONSISTENT],
        "acceptance_rate": _rate(accepted, attempts),
        "decline_rate": _rate(counts[DECLINED], attempts),
        "completion_rate": _rate(counts[COMPLETED], attempts),
        "cancellation_rate": _rate(cancelled, attempts),
    }


def _is_attempt_of(target: dict | None, outcome: dict) -> bool:
    """Whether `target` (the event an outcome's worker_request_event_id
    names) is a worker_requested event of the same request and worker. The
    schema's foreign key only proves that some event has that id."""
    return (
        target is not None
        and target["event_type"] == "worker_requested"
        and target["request_id"] == outcome["request_id"]
        and target["worker_id"] == outcome["worker_id"]
    )


def _distribution(values: list) -> dict:
    return {
        "min": min(values),
        "max": max(values),
        "mean": statistics.fmean(values),
        "median": float(statistics.median(values)),  # always a float: 3.0 and 3.5 alike
        "histogram": {str(value): count for value, count in sorted(Counter(values).items())},
    }


def build_report(conn: sqlite3.Connection, *, now: datetime | None = None) -> dict:
    """The report for an open (read-only) marketplace database connection.

    Every query runs inside ONE read transaction, begun before the first of
    them, so they all see the same snapshot: a server committing meanwhile
    is either wholly visible or not at all (in the rollback-journal mode the
    marketplace uses, its commit waits until the report's read lock is
    released). The transaction is always ended with a rollback -- it never
    wrote anything -- including when the report fails. A transaction the
    caller already opened is left to the caller."""
    owns_transaction = not conn.in_transaction
    if owns_transaction:
        conn.execute("BEGIN")
    try:
        return _build_report(conn, now=now)
    finally:
        if owns_transaction:
            conn.rollback()


def _build_report(conn: sqlite3.Connection, *, now: datetime | None) -> dict:
    tables = _tables(conn)
    missing = [table for table in REQUIRED_TABLES if table not in tables]
    if missing:
        raise ReportError(f"not a marketplace database (missing table(s): {', '.join(missing)})")
    ledger_present = EVENT_TABLE in tables

    request_ids = [row["id"] for row in conn.execute("SELECT id FROM service_request")]
    sets = [dict(row) for row in conn.execute(
        """SELECT recommendation_set.id, recommendation_set.request_id, recommendation_set.model_version,
                  recommendation_set.candidate_count,
                  (SELECT COUNT(*) FROM recommendation WHERE recommendation.set_id = recommendation_set.id) AS shown
           FROM recommendation_set""",
    )]
    events = []
    if ledger_present:
        events = [dict(row) for row in conn.execute(
            """SELECT id, request_id, sequence, event_type, from_status, worker_id, recommendation_set_id,
                      recommended_rank, worker_request_event_id
               FROM service_request_event ORDER BY request_id, sequence""",
        )]

    with_created = {event["request_id"] for event in events if event["event_type"] == "created"}
    partial = {request_id for request_id in request_ids if request_id not in with_created}

    attempts = [event for event in events if event["event_type"] == "worker_requested"]
    by_id = {event["id"]: event for event in events}
    linked = defaultdict(list)
    without_attempt = invalid_links = 0
    for event in events:
        link = event["worker_request_event_id"]
        if link is not None:
            if _is_attempt_of(by_id.get(link), event):
                linked[link].append(event)
            else:
                # Malformed history: the link names no attempt of this request
                # and worker. Counted, and attributed to no attempt, model
                # version or rank -- never folded into a real attempt.
                invalid_links += 1
        elif event["event_type"] in ("accepted", "declined", "completed") or (
            event["event_type"] == "cancelled" and event["from_status"] in ("REQUESTED", "ACCEPTED")
        ):
            without_attempt += 1  # the outcome of an attempt made before the ledger existed
    state_of = {attempt["id"]: attempt_state(linked[attempt["id"]]) for attempt in attempts}

    set_version = {row["id"]: row["model_version"] for row in sets}
    sets_by_version = defaultdict(list)
    for row in sets:
        sets_by_version[row["model_version"]].append(row)
    attempts_by_version = defaultdict(list)
    unattributed = []
    for attempt in attempts:
        if attempt["recommendation_set_id"] is None:
            unattributed.append(attempt)
        else:
            attempts_by_version[set_version[attempt["recommendation_set_id"]]].append(attempt)

    by_version = {}
    for version, version_sets in sorted(sets_by_version.items()):
        version_attempts = attempts_by_version[version]
        requests = {row["request_id"] for row in version_sets}
        empty = sum(1 for row in version_sets if row["shown"] == 0)
        sets_with_attempt = {attempt["recommendation_set_id"] for attempt in version_attempts}
        buckets = defaultdict(list)
        for attempt in version_attempts:
            rank = attempt["recommended_rank"]
            buckets[OFF_LIST if rank is None else str(rank)].append(state_of[attempt["id"]])
        on_list = {key: len(states) for key, states in buckets.items() if key != OFF_LIST}
        off_list = len(buckets.get(OFF_LIST, []))
        by_version[version] = {
            "recommendation_sets": len(version_sets),
            "empty_sets": empty,
            "empty_set_share": _rate(empty, len(version_sets)),
            "candidate_count": _distribution([row["candidate_count"] for row in version_sets]),
            "service_requests": len(requests),
            "service_requests_with_partial_history": len(requests & partial),
            "worker_request_attempts": len(version_attempts),
            "attempts_per_recommendation_set": _rate(len(version_attempts), len(version_sets)),
            "recommendation_sets_with_attempt": len(sets_with_attempt),
            "share_of_recommendation_sets_with_attempt": _rate(len(sets_with_attempt), len(version_sets)),
            "requested_rank_distribution": dict(sorted(on_list.items(), key=lambda item: int(item[0]))),
            "off_list_attempts": off_list,
            "off_list_share": _rate(off_list, len(version_attempts)),
            "outcomes": outcome_summary([state_of[attempt["id"]] for attempt in version_attempts]),
            "outcomes_by_rank": {
                key: outcome_summary(buckets[key])
                for key in sorted(buckets, key=lambda key: (key == OFF_LIST, int(key) if key != OFF_LIST else 0))
            },
        }

    return {
        "report": REPORT_FORMAT,
        "generated_at": (now or datetime.now(timezone.utc)).isoformat(),
        "ledger_present": ledger_present,
        "policy": {
            "serving": "deterministic",
            "randomized_exposure": False,
            "impressions_logged": False,
            "off_policy_estimates_supported": False,
        },
        "limitations": list(LIMITATIONS),
        "totals": {
            "service_requests": len(request_ids),
            "service_requests_with_partial_history": len(partial),
            "lifecycle_events": len(events),
            "recommendation_sets": len(sets),
            "worker_request_attempts": len(attempts),
            "outcome_events_without_attempt": without_attempt,
            "outcome_events_with_invalid_attempt_link": invalid_links,
            "inconsistent_attempts": sum(1 for state in state_of.values() if state == INCONSISTENT),
        },
        "attempts_without_recommendation_set": {
            "worker_request_attempts": len(unattributed),
            "outcomes": outcome_summary([state_of[attempt["id"]] for attempt in unattributed]),
        },
        "by_model_version": by_version,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m marketplace.outcomes",
        description="Read-only, descriptive outcome report of marketplace recommendations (JSON on stdout).",
    )
    parser.add_argument("--db-path", required=True, help="an existing marketplace SQLite database")
    args = parser.parse_args(argv)
    try:
        conn = open_read_only(args.db_path)
        try:
            report = build_report(conn)
        finally:
            conn.close()
    except ReportError as exc:
        print(f"marketplace.outcomes: {exc}", file=sys.stderr)
        return 2
    except sqlite3.Error:
        # Never the exception's own text: fixed wording only.
        print("marketplace.outcomes: the database could not be read", file=sys.stderr)
        return 2
    except Exception:  # noqa: BLE001 -- any other failure: no traceback, no exception text (it can name ids)
        print("marketplace.outcomes: internal error; no report was produced", file=sys.stderr)
        return 1
    json.dump(report, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
