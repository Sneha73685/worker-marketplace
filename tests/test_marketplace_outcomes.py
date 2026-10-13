"""
Marketplace M6: the read-only outcome report (marketplace/outcomes.py,
docs/marketplace.md "Outcome report"). Exact metrics over a small fixed
event history built through the real db operations; the CLI against a
read-only database; refusal of unreadable databases; no personal data in
the output; no research (or third-party) imports.
"""

import ast
import hashlib
import json
import os
import sqlite3
import stat
import subprocess
import sys
import uuid
from contextlib import closing
from pathlib import Path

import pytest

from marketplace import db, outcomes

REPO_ROOT = Path(__file__).resolve().parent.parent
RESEARCH_PACKAGES = ("simulator", "features", "models", "evaluation", "experiments", "demo")

NAMES = ("Asha Customer", "Worker One", "Worker Two", "Worker Three", "Worker Four")
PHONES = ("9800000000", "9811111111", "9822222222", "9833333333", "9844444444")
DESCRIPTIONS = tuple(f"Private job description number {n}" for n in range(1, 10))


def _always(*_args):
    return True


def _ts(minute: int) -> str:
    return f"2026-10-01T10:{minute:02d}:00+00:00"


def _set(conn, request, version, minute, candidate_count, ranked_workers):
    return db.create_recommendation_set(
        conn, request_id=request["id"], model_version=version, generated_at=_ts(minute),
        candidate_count=candidate_count, request_snapshot="{}",
        ranked=[{"worker_id": w["id"], "rank": rank, "score": 1.0 / rank} for rank, w in enumerate(ranked_workers, 1)],
    )


def _hire(conn, request, worker):
    return db.request_worker(conn, request["id"], worker["id"], is_eligible=_always)


@pytest.fixture
def history(tmp_path):
    """The fixed history (docs: expected values in the tests below).

    model-a: R1 [W1,W2,W3] W2 (rank 2) declines, W1 (rank 1) accepts and completes
             R2 empty set, W4 requested (off-list), no answer yet
             R3 [W1] W1 (rank 1) accepts, customer cancels
             R4 [W3,W1] W3 (rank 1) requested, customer cancels before an answer
             R8 [W2] a request (and its assignment) from before the ledger; W2 accepts
    model-b: R5 [W2,W1] W1 (rank 2) accepts, job not done yet
             R6 older set [W3], latest set [W4]: W3 requested (off-list) declines;
                W3 requested again (off-list), accepts and completes
    no set:  R7 W1 requested, declines
             R9 cancelled while OPEN
    """
    path = tmp_path / "marketplace.db"
    db.init_db(path)
    with db.transaction(path, immediate=True) as conn:
        customer = db.create_customer(conn, name=NAMES[0], phone=PHONES[0], zone_id="koramangala")
        w1, w2, w3, w4 = (
            db.create_worker(
                conn, name=name, phone=phone, zone_id="koramangala", service_radius_km=8, category_id="electrical",
                years_experience=5, price=400,
            )
            for name, phone in zip(NAMES[1:], PHONES[1:])
        )
        r = {
            n: db.create_service_request(conn, customer_id=customer["id"], description=DESCRIPTIONS[n - 1],
                                         zone_id="koramangala")
            for n in (1, 2, 3, 4, 5, 6, 7, 9)  # R8 is written below as a pre-ledger request
        }

        _set(conn, r[1], "model-a", 1, 3, [w1, w2, w3])
        _hire(conn, r[1], w2)
        db.decline_service_request(conn, r[1]["id"], w2["id"])
        _hire(conn, r[1], w1)
        db.accept_service_request(conn, r[1]["id"], w1["id"], share_contact=True, contact_phone=w1["phone"])
        db.complete_service_request(conn, r[1]["id"], w1["id"])

        _set(conn, r[2], "model-a", 2, 0, [])
        _hire(conn, r[2], w4)

        _set(conn, r[3], "model-a", 3, 5, [w1])
        _hire(conn, r[3], w1)
        db.accept_service_request(conn, r[3]["id"], w1["id"], share_contact=True, contact_phone=w1["phone"])
        db.cancel_service_request(conn, r[3]["id"])

        _set(conn, r[4], "model-a", 4, 2, [w3, w1])
        _hire(conn, r[4], w3)
        db.cancel_service_request(conn, r[4]["id"])

        _set(conn, r[5], "model-b", 5, 2, [w2, w1])
        _hire(conn, r[5], w1)
        db.accept_service_request(conn, r[5]["id"], w1["id"], share_contact=True, contact_phone=w1["phone"])

        _set(conn, r[6], "model-b", 6, 1, [w3])
        _set(conn, r[6], "model-b", 7, 1, [w4])
        _hire(conn, r[6], w3)
        db.decline_service_request(conn, r[6]["id"], w3["id"])
        _hire(conn, r[6], w3)
        db.accept_service_request(conn, r[6]["id"], w3["id"], share_contact=True, contact_phone=w3["phone"])
        db.complete_service_request(conn, r[6]["id"], w3["id"])

        _hire(conn, r[7], w1)
        db.decline_service_request(conn, r[7]["id"], w1["id"])

        # R8 is a request from before Marketplace M6: written straight to the
        # table (no created event), already assigned to W2.
        conn.execute(
            """INSERT INTO service_request (id, customer_id, description, zone_id, status, requested_worker_id,
                                            created_at, requested_at)
               VALUES ('r8-pre-ledger', ?, ?, 'koramangala', 'REQUESTED', ?, ?, ?)""",
            (customer["id"], DESCRIPTIONS[7], w2["id"], _ts(0), _ts(0)),
        )
        _set(conn, {"id": "r8-pre-ledger"}, "model-a", 0, 1, [w2])
        db.accept_service_request(conn, "r8-pre-ledger", w2["id"], share_contact=False)

        db.cancel_service_request(conn, r[9]["id"])
    ids = {customer["id"], w1["id"], w2["id"], w3["id"], w4["id"], "r8-pre-ledger", *(x["id"] for x in r.values())}
    with db.transaction(path) as conn:
        ids |= {row[0] for row in conn.execute("SELECT id FROM recommendation_set")}
        ids |= {row[0] for row in conn.execute("SELECT id FROM service_request_event")}
    return path, ids


def _report(path):
    with closing(outcomes.open_read_only(path)) as conn:
        return outcomes.build_report(conn)


def _summary(attempts, awaiting=0, in_progress=0, declined=0, completed=0, cancelled_before=0, cancelled_after=0):
    accepted = in_progress + completed + cancelled_after

    def rate(n):
        return n / attempts if attempts else None

    return {
        "attempts": attempts, "awaiting_response": awaiting, "accepted_in_progress": in_progress,
        "declined": declined, "completed": completed, "cancelled_before_acceptance": cancelled_before,
        "cancelled_after_acceptance": cancelled_after, "accepted": accepted, "unresolved": awaiting + in_progress,
        "inconsistent_excluded": 0, "acceptance_rate": rate(accepted), "decline_rate": rate(declined),
        "completion_rate": rate(completed), "cancellation_rate": rate(cancelled_before + cancelled_after),
    }


# ---------------------------------------------------------------------------
# Exact metrics
# ---------------------------------------------------------------------------

def test_totals(history):
    report = _report(history[0])
    assert report["report"] == "marketplace-outcomes/1"
    assert report["ledger_present"] is True
    assert report["totals"] == {
        "service_requests": 9,
        "service_requests_with_partial_history": 1,  # R8
        "lifecycle_events": 30,
        "recommendation_sets": 8,
        "worker_request_attempts": 9,
        "outcome_events_without_attempt": 1,  # R8's acceptance: its attempt predates the ledger
        "outcome_events_with_invalid_attempt_link": 0,
        "inconsistent_attempts": 0,
    }
    assert report["attempts_without_recommendation_set"] == {
        "worker_request_attempts": 1, "outcomes": _summary(1, declined=1),
    }


def test_model_a(history):
    a = _report(history[0])["by_model_version"]["model-a"]
    assert a == {
        "recommendation_sets": 5,
        "empty_sets": 1,
        "empty_set_share": 0.2,
        "candidate_count": {"min": 0, "max": 5, "mean": 2.2, "median": 2,
                            "histogram": {"0": 1, "1": 1, "2": 1, "3": 1, "5": 1}},
        "service_requests": 5,
        "service_requests_with_partial_history": 1,
        "worker_request_attempts": 5,
        "attempts_per_recommendation_set": 1.0,
        "recommendation_sets_with_attempt": 4,
        "share_of_recommendation_sets_with_attempt": 0.8,
        "requested_rank_distribution": {"1": 3, "2": 1},
        "off_list_attempts": 1,
        "off_list_share": 0.2,
        "outcomes": _summary(5, awaiting=1, declined=1, completed=1, cancelled_before=1, cancelled_after=1),
        "outcomes_by_rank": {
            "1": _summary(3, completed=1, cancelled_before=1, cancelled_after=1),
            "2": _summary(1, declined=1),
            "off_list": _summary(1, awaiting=1),
        },
    }


def test_model_b_counts_repeated_attempts_by_the_same_worker_separately(history):
    b = _report(history[0])["by_model_version"]["model-b"]
    assert b == {
        "recommendation_sets": 3,
        "empty_sets": 0,
        "empty_set_share": 0.0,
        "candidate_count": {"min": 1, "max": 2, "mean": 4 / 3, "median": 1, "histogram": {"1": 2, "2": 1}},
        "service_requests": 2,
        "service_requests_with_partial_history": 0,
        "worker_request_attempts": 3,
        "attempts_per_recommendation_set": 1.0,
        "recommendation_sets_with_attempt": 2,  # R6's older set got none: attribution uses the latest
        "share_of_recommendation_sets_with_attempt": 2 / 3,
        "requested_rank_distribution": {"2": 1},
        "off_list_attempts": 2,
        "off_list_share": 2 / 3,
        "outcomes": _summary(3, in_progress=1, declined=1, completed=1),
        "outcomes_by_rank": {
            "2": _summary(1, in_progress=1),
            "off_list": _summary(2, declined=1, completed=1),  # W3 twice: one declined, one completed
        },
    }


def test_versions_and_policy_metadata(history):
    report = _report(history[0])
    assert sorted(report["by_model_version"]) == ["model-a", "model-b"]
    assert report["policy"] == {
        "serving": "deterministic", "randomized_exposure": False, "impressions_logged": False,
        "off_policy_estimates_supported": False,
    }
    text = " ".join(report["limitations"])
    for phrase in ("deterministic", "impression", "latest stored recommendation set", "not causal",
                   "IPS, SNIPS and doubly robust", "partial history"):
        assert phrase in text


@pytest.mark.parametrize(("events", "state"), [
    ([], outcomes.AWAITING_RESPONSE),
    ([{"event_type": "accepted", "from_status": "REQUESTED"}], outcomes.ACCEPTED_IN_PROGRESS),
    ([{"event_type": "declined", "from_status": "REQUESTED"}], outcomes.DECLINED),
    ([{"event_type": "accepted", "from_status": "REQUESTED"}, {"event_type": "completed", "from_status": "ACCEPTED"}],
     outcomes.COMPLETED),
    ([{"event_type": "cancelled", "from_status": "REQUESTED"}], outcomes.CANCELLED_BEFORE_ACCEPTANCE),
    ([{"event_type": "accepted", "from_status": "REQUESTED"}, {"event_type": "cancelled", "from_status": "ACCEPTED"}],
     outcomes.CANCELLED_AFTER_ACCEPTANCE),
    ([{"event_type": "accepted", "from_status": "REQUESTED"}, {"event_type": "declined", "from_status": "REQUESTED"}],
     outcomes.INCONSISTENT),
    ([{"event_type": "completed", "from_status": "ACCEPTED"}], outcomes.INCONSISTENT),
    ([{"event_type": "cancelled", "from_status": "ACCEPTED"}], outcomes.INCONSISTENT),
    ([{"event_type": "declined", "from_status": "REQUESTED"}, {"event_type": "cancelled", "from_status": "REQUESTED"}],
     outcomes.INCONSISTENT),
])
def test_each_attempt_has_exactly_one_state(events, state):
    assert outcomes.attempt_state(events) == state


def test_inconsistent_attempts_are_excluded_from_rates():
    summary = outcomes.outcome_summary([outcomes.DECLINED, outcomes.INCONSISTENT, outcomes.AWAITING_RESPONSE])
    assert (summary["attempts"], summary["inconsistent_excluded"], summary["decline_rate"]) == (2, 1, 0.5)
    assert outcomes.outcome_summary([])["acceptance_rate"] is None


def test_a_database_from_before_the_ledger_is_all_partial_history(tmp_path):
    path = tmp_path / "m5.db"
    conn = sqlite3.connect(path)
    conn.executescript(db.SCHEMA_PATH.read_text())  # the M5 schema only
    conn.execute("INSERT INTO customer VALUES ('c', 'X', '9800000000', 'koramangala', '2026-01-01T00:00:00+00:00')")
    conn.execute(
        "INSERT INTO service_request (id, customer_id, description, zone_id, status, created_at)"
        " VALUES ('r', 'c', 'd', 'koramangala', 'OPEN', '2026-01-01T00:00:00+00:00')",
    )
    conn.execute("INSERT INTO recommendation_set VALUES ('s', 'r', 'm', '2026-01-01T00:00:00+00:00', 0, '{}')")
    conn.commit()
    conn.close()
    report = _report(path)
    assert report["ledger_present"] is False
    assert report["totals"]["service_requests_with_partial_history"] == 1
    assert report["by_model_version"]["m"]["service_requests_with_partial_history"] == 1
    assert report["by_model_version"]["m"]["worker_request_attempts"] == 0
    assert "service_request_event" not in {row[0] for row in sqlite3.connect(path).execute(
        "SELECT name FROM sqlite_master")}  # the report never migrates


def test_an_empty_database_reports_zeros(tmp_path):
    path = tmp_path / "empty.db"
    db.init_db(path)
    report = _report(path)
    assert report["by_model_version"] == {}
    assert set(report["totals"].values()) == {0}


# ---------------------------------------------------------------------------
# The CLI: read-only, JSON, safe failures
# ---------------------------------------------------------------------------

def _run(*args):
    return subprocess.run(
        [sys.executable, "-m", "marketplace.outcomes", *args], cwd=REPO_ROOT, capture_output=True, text=True,
        env={**os.environ, "MARKETPLACE_DB_PATH": "/nonexistent/never-used.db"},
    )


def _fingerprint(directory: Path) -> dict:
    """Every file in the directory: contents hash, size, mtime and mode."""
    return {
        path.name: (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_size, path.stat().st_mtime_ns,
                    path.stat().st_mode)
        for path in sorted(directory.iterdir())
    }


def test_the_cli_reads_a_read_only_database_and_changes_nothing(history):
    path, _ = history
    directory = path.parent
    os.chmod(path, stat.S_IRUSR)
    os.chmod(directory, stat.S_IRUSR | stat.S_IXUSR)  # no journal or temp file could be created here either
    try:
        before = _fingerprint(directory)
        result = _run("--db-path", str(path))
        after = _fingerprint(directory)
    finally:
        os.chmod(directory, stat.S_IRWXU)
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert after == before
    report = json.loads(result.stdout)
    assert report["totals"] == _report(path)["totals"]
    assert report["by_model_version"] == _report(path)["by_model_version"]


def test_running_the_report_leaves_a_writable_database_byte_identical(history):
    path, _ = history
    before = _fingerprint(path.parent)
    assert _run("--db-path", str(path)).returncode == 0
    _report(path)
    assert _fingerprint(path.parent) == before


def test_the_output_holds_no_personal_data_or_ids(history):
    path, ids = history
    result = _run("--db-path", str(path))
    assert result.returncode == 0
    for secret in (*NAMES, *PHONES, *DESCRIPTIONS, *ids):
        assert secret not in result.stdout, secret


def test_a_missing_file_is_refused_and_not_created(tmp_path):
    path = tmp_path / "missing.db"
    result = _run("--db-path", str(path))
    assert (result.returncode, result.stdout) == (2, "")
    assert result.stderr == "marketplace.outcomes: no database file at the given path\n"
    assert not path.exists()


def test_a_file_that_is_not_a_database_is_refused_unchanged(tmp_path):
    path = tmp_path / "notes.db"
    path.write_text("Asha 9800000000 secret notes, not SQLite at all")
    before = _fingerprint(tmp_path)
    result = _run("--db-path", str(path))
    assert (result.returncode, result.stdout) == (2, "")
    assert result.stderr == "marketplace.outcomes: the database could not be read\n"
    assert "9800000000" not in result.stderr
    assert _fingerprint(tmp_path) == before


def test_a_sqlite_file_without_marketplace_tables_is_refused(tmp_path):
    path = tmp_path / "other.db"
    sqlite3.connect(path).execute("CREATE TABLE something (x)").connection.commit()
    result = _run("--db-path", str(path))
    assert result.returncode == 2
    assert result.stderr == (
        "marketplace.outcomes: not a marketplace database "
        "(missing table(s): service_request, recommendation_set, recommendation)\n"
    )


def test_the_db_path_argument_is_required():
    result = _run()
    assert result.returncode == 2
    assert "--db-path" in result.stderr


def test_the_report_cannot_write_even_by_mistake(history):
    path, _ = history
    with closing(outcomes.open_read_only(path)) as conn:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("CREATE TABLE sneaky (x)")


# ---------------------------------------------------------------------------
# Imports: standard library only, nothing from research
# ---------------------------------------------------------------------------

def test_the_report_module_imports_only_the_standard_library():
    tree = ast.parse((REPO_ROOT / "marketplace" / "outcomes.py").read_text())
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            modules.add(node.module.split(".")[0])
    assert modules - {"__future__"} <= set(sys.stdlib_module_names), modules


def test_importing_and_running_the_report_loads_no_research_code(history):
    path, _ = history
    code = (
        "import sys, io, contextlib; import marketplace.outcomes as o\n"
        f"with contextlib.redirect_stdout(io.StringIO()): assert o.main(['--db-path', {str(path)!r}]) == 0\n"
        "loaded = sorted(m for m in sys.modules if m.split('.')[0] in "
        f"{sorted(RESEARCH_PACKAGES + ('flask', 'pandas', 'numpy', 'yaml', 'lightgbm'))!r})\n"
        "loaded += [m for m in sys.modules if m.startswith('marketplace.') and m != 'marketplace.outcomes']\n"
        "print(loaded); sys.exit(1 if loaded else 0)"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


# ---------------------------------------------------------------------------
# One read snapshot, even with a server writing meanwhile (review finding F2)
# ---------------------------------------------------------------------------

class _HookedConnection:
    """The report's real connection, plus a hook run once right after the
    report has read the recommendation sets -- i.e. in the middle of the
    report, between its queries."""

    def __init__(self, conn, hook):
        self._conn, self._hook, self.fired = conn, hook, False

    def execute(self, sql, *args):
        cursor = self._conn.execute(sql, *args)
        if not self.fired and "FROM recommendation_set" in sql:
            self.fired = True
            rows = cursor.fetchall()
            self._hook()
            return iter(rows)
        return cursor

    def __getattr__(self, name):
        return getattr(self._conn, name)


def _writer(path):
    """A server-side connection that never waits for a lock (timeout 0), so
    whether it can commit is decided at once -- no sleeping, no races."""
    conn = sqlite3.connect(path, timeout=0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _live_db(tmp_path):
    path = tmp_path / "live.db"
    db.init_db(path)
    with db.transaction(path, immediate=True) as conn:
        customer = db.create_customer(conn, name=NAMES[0], phone=PHONES[0], zone_id="koramangala")
        worker = db.create_worker(
            conn, name=NAMES[1], phone=PHONES[1], zone_id="koramangala", service_radius_km=8,
            category_id="electrical", years_experience=5, price=400,
        )
        old = db.create_service_request(conn, customer_id=customer["id"], description="a", zone_id="koramangala")
        new = db.create_service_request(conn, customer_id=customer["id"], description="b", zone_id="koramangala")
        _set(conn, old, "model-old", 1, 1, [worker])
        _hire(conn, old, worker)
    return path, worker, new


def _consistent(report):
    """Totals agree with the per-version and unattributed sections."""
    versions = report["by_model_version"].values()
    totals = report["totals"]
    return (
        sum(v["recommendation_sets"] for v in versions) == totals["recommendation_sets"]
        and sum(v["worker_request_attempts"] for v in versions)
        + report["attempts_without_recommendation_set"]["worker_request_attempts"] == totals["worker_request_attempts"]
    )


def test_a_writer_cannot_commit_into_the_middle_of_a_report(tmp_path):
    path, worker, new = _live_db(tmp_path)
    writer = _writer(path)
    outcome = {}

    def server_writes_meanwhile():
        # A new set and a worker request from it -- exactly the rows that, read
        # by only some of the report's queries, made the old report crash.
        writer.execute("BEGIN IMMEDIATE")
        _set(writer, new, "model-new", 2, 1, [worker])
        _hire(writer, new, worker)
        try:
            writer.commit()
            outcome["commit"] = "committed"
        except sqlite3.OperationalError as exc:
            outcome["commit"] = str(exc)

    with closing(outcomes.open_read_only(path)) as conn:
        hooked = _HookedConnection(conn, server_writes_meanwhile)
        report = outcomes.build_report(hooked)
        assert hooked.fired
        assert not conn.in_transaction  # the read transaction was ended
        assert conn.total_changes == 0  # and it wrote nothing

    # The report held one snapshot from its first query to its last, so the
    # writer could not commit in between ...
    assert outcome["commit"] == "database is locked"
    # ... and every query saw the state before the write: no KeyError, no mix.
    assert sorted(report["by_model_version"]) == ["model-old"]
    assert report["totals"]["recommendation_sets"] == 1
    assert report["totals"]["worker_request_attempts"] == 1
    assert report["totals"]["lifecycle_events"] == 3  # 2 created + 1 worker_requested
    assert _consistent(report)

    # Once the report has finished, the server's commit goes through, and the
    # next report sees all of it at once.
    writer.commit()
    writer.close()
    after = _report(path)
    assert sorted(after["by_model_version"]) == ["model-new", "model-old"]
    assert (after["totals"]["recommendation_sets"], after["totals"]["worker_request_attempts"]) == (2, 2)
    assert _consistent(after)


def test_the_read_transaction_is_ended_when_the_report_fails(tmp_path):
    path, _, _ = _live_db(tmp_path)

    def fail():
        raise RuntimeError("the report fails half way")

    with closing(outcomes.open_read_only(path)) as conn:
        with pytest.raises(RuntimeError):
            outcomes.build_report(_HookedConnection(conn, fail))
        assert not conn.in_transaction
        # No read lock is left behind: a writer that never waits commits at once.
        writer = _writer(path)
        writer.execute("BEGIN IMMEDIATE")
        writer.execute("UPDATE worker SET availability = 'unavailable'")
        writer.commit()
        writer.close()


def test_an_unexpected_failure_exits_nonzero_without_a_traceback_or_ids(history, monkeypatch, capsys):
    path, _ = history
    secret_id = str(uuid.uuid4())

    def broken(conn, **kwargs):
        raise KeyError(secret_id)

    monkeypatch.setattr(outcomes, "build_report", broken)
    assert outcomes.main(["--db-path", str(path)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""  # no partial or empty report
    assert captured.err == "marketplace.outcomes: internal error; no report was produced\n"
    assert secret_id not in captured.err and "Traceback" not in captured.err


# ---------------------------------------------------------------------------
# Invalid attempt links are reported, never dropped (review finding F3)
# ---------------------------------------------------------------------------

def _raw_outcome(conn, *, request_id, event_type, from_status, to_status, worker_id, link):
    """An outcome event written by direct SQL. Every schema constraint holds
    (CHECKs, foreign keys, uniqueness); only the link's target is wrong."""
    (sequence,) = conn.execute(
        "SELECT MAX(sequence) + 1 FROM service_request_event WHERE request_id = ?", (request_id,),
    ).fetchone()
    conn.execute(
        """INSERT INTO service_request_event (id, request_id, sequence, event_type, from_status, to_status, worker_id,
                                              actor_role, occurred_at, worker_request_event_id)
           VALUES (?, ?, ?, ?, ?, ?, ?, 'worker', '2026-10-01T11:00:00+00:00', ?)""",
        (str(uuid.uuid4()), request_id, sequence, event_type, from_status, to_status, worker_id, link),
    )


@pytest.fixture
def mislinked(tmp_path):
    """Four requests, each with one attempt from set "m": R1 and R2 by W1, R3
    and R4 by W2. Then three malformed outcomes, and one valid decline:
      - R1 accepted (W1), linked to R1's *created* event;
      - R1 completed (W1), linked to R2's attempt (same worker, other request);
      - R3 declined by W1, linked to R3's attempt, which is W2's;
      - R4: W2 really declines (valid link).
    """
    path = tmp_path / "mislinked.db"
    db.init_db(path)
    with db.transaction(path, immediate=True) as conn:
        customer = db.create_customer(conn, name=NAMES[0], phone=PHONES[0], zone_id="koramangala")
        w1, w2 = (
            db.create_worker(conn, name=n, phone=p, zone_id="koramangala", service_radius_km=8,
                             category_id="electrical", years_experience=5, price=400)
            for n, p in zip(NAMES[1:3], PHONES[1:3])
        )
        requests = [
            db.create_service_request(conn, customer_id=customer["id"], description=d, zone_id="koramangala")
            for d in DESCRIPTIONS[:4]
        ]
        for minute, (request, worker) in enumerate(zip(requests, (w1, w1, w2, w2))):
            _set(conn, request, "m", minute, 2, [w1, w2])
            _hire(conn, request, worker)
        events = {r["id"]: db.list_service_request_events(conn, r["id"]) for r in requests}
        r1, r2, r3, r4 = (r["id"] for r in requests)
        _raw_outcome(conn, request_id=r1, event_type="accepted", from_status="REQUESTED", to_status="ACCEPTED",
                     worker_id=w1["id"], link=events[r1][0]["id"])
        _raw_outcome(conn, request_id=r1, event_type="completed", from_status="ACCEPTED", to_status="COMPLETED",
                     worker_id=w1["id"], link=events[r2][1]["id"])
        _raw_outcome(conn, request_id=r3, event_type="declined", from_status="REQUESTED", to_status="OPEN",
                     worker_id=w1["id"], link=events[r3][1]["id"])
        db.decline_service_request(conn, r4, w2["id"])
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    assert [events[r1][0]["event_type"], events[r2][1]["event_type"]] == ["created", "worker_requested"]
    return path


def test_invalid_attempt_links_are_counted_and_attributed_to_nothing(mislinked):
    report = _report(mislinked)
    totals = report["totals"]
    assert totals["outcome_events_with_invalid_attempt_link"] == 3
    assert totals["outcome_events_without_attempt"] == 0  # not mistaken for pre-ledger outcomes
    assert totals["inconsistent_attempts"] == 0  # not double-counted as inconsistent attempts
    assert totals["lifecycle_events"] == 4 * 2 + 3 + 1
    m = report["by_model_version"]["m"]
    # No attempt received a malformed outcome: R1-R3's attempts still await an
    # answer; only R4's valid decline counts.
    assert m["outcomes"] == _summary(4, awaiting=3, declined=1)
    assert m["outcomes_by_rank"] == {"1": _summary(2, awaiting=2), "2": _summary(2, awaiting=1, declined=1)}


def test_the_invalid_link_count_reaches_the_cli_output(mislinked):
    result = _run("--db-path", str(mislinked))
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["totals"]["outcome_events_with_invalid_attempt_link"] == 3


# ---------------------------------------------------------------------------
# candidate_count.median is always a float (review finding F5)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(("values", "median", "text"), [
    ([3], 3.0, '"median": 3.0'),
    ([5, 1, 3], 3.0, '"median": 3.0'),
    ([3, 4], 3.5, '"median": 3.5'),
    ([2, 4, 1, 6], 3.0, '"median": 3.0'),
])
def test_the_median_is_always_a_float(values, median, text):
    distribution = outcomes._distribution(values)
    assert type(distribution["median"]) is float and distribution["median"] == median
    assert text in json.dumps(distribution)


def test_the_cli_writes_the_median_as_a_float_for_odd_and_even_set_counts(history, tmp_path):
    report = json.loads(_run("--db-path", str(history[0])).stdout)
    assert [type(v["candidate_count"]["median"]) for v in report["by_model_version"].values()] == [float, float]
    assert report["by_model_version"]["model-a"]["candidate_count"]["median"] == 2.0  # 5 sets
    path = tmp_path / "even.db"
    db.init_db(path)
    with db.transaction(path, immediate=True) as conn:
        customer = db.create_customer(conn, name=NAMES[0], phone=PHONES[0], zone_id="koramangala")
        request = db.create_service_request(conn, customer_id=customer["id"], description="a", zone_id="koramangala")
        _set(conn, request, "v", 1, 3, [])
        _set(conn, request, "v", 2, 4, [])
    result = _run("--db-path", str(path))
    assert '"median": 3.5' in result.stdout
    assert json.loads(result.stdout)["by_model_version"]["v"]["candidate_count"]["median"] == 3.5
