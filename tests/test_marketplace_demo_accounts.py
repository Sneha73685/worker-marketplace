"""
Demo-worker accounts (marketplace/demo_seed.py --allow-demo-data
[--reset-demo-passwords]) and the two narrow data-layer helpers behind them,
against temporary marketplace databases -- never the developer's
instance/marketplace.db. Password hashing uses a cheap pbkdf2 method.
"""

import re
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from marketplace import auth, db, demo_seed

BROWSER = {"Origin": "http://localhost:5173", "Sec-Fetch-Site": "same-origin"}
AUTH = "/api/marketplace/auth"
CREDENTIAL = re.compile(r"^  phone=(\S+) password=(\S+) \((.+)\)$", re.MULTILINE)
DEMO_PHONES = [worker["phone"] for worker in demo_seed.DEMO_WORKERS]
NOW = datetime(2026, 10, 11, 12, 0, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def cheap_hashing(monkeypatch):
    monkeypatch.setattr(auth, "PASSWORD_HASH_METHOD", "pbkdf2:sha256:1")


@pytest.fixture
def db_file(tmp_path, monkeypatch):
    path = tmp_path / "marketplace.db"
    monkeypatch.setenv("MARKETPLACE_DB_PATH", str(path))
    return path


@pytest.fixture
def client(db_file):
    from demo.app import app
    return app.test_client()


def _seed(capsys, *flags, code=None):
    """Run the CLI; return (stdout, stderr). `code`: the expected SystemExit status."""
    argv = ["--allow-demo-data", *flags]
    if code is None:
        demo_seed.main(argv)
    else:
        with pytest.raises(SystemExit) as exit_info:
            demo_seed.main(argv)
        assert exit_info.value.code == code
    captured = capsys.readouterr()
    return captured.out, captured.err


def _credentials(out) -> dict:
    return {phone: password for phone, password, _ in CREDENTIAL.findall(out)}


def _accounts(db_file) -> dict:
    with db.transaction(db_file) as conn:
        return {row["worker_id"] or row["customer_id"]: dict(row) for row in conn.execute("SELECT * FROM account")}


def _sessions(db_file) -> list:
    with db.transaction(db_file) as conn:
        return [dict(row) for row in conn.execute("SELECT * FROM auth_session ORDER BY id")]


def _database_text(db_file) -> str:
    with db.transaction(db_file) as conn:
        tables = [row["name"] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        return "\n".join(repr(tuple(row)) for table in tables for row in conn.execute(f"SELECT * FROM {table}"))


def _login(client, phone, password):
    return client.post(f"{AUTH}/login", json={"phone": phone, "password": password}, headers=BROWSER)


def _signup(client, body):
    response = client.post(f"{AUTH}/signup", json=body, headers=BROWSER)
    assert response.status_code == 201, response.get_json()
    client.delete_cookie("mp_session")
    return response.get_json()


WORKER_SIGNUP = {
    "role": "worker", "password": "a real worker's password", "name": "Ravi", "zone_id": "jayanagar",
    "service_radius_km": 8, "category_id": "plumbing", "years_experience": 6, "price": 400,
}


# ---------------------------------------------------------------------------
# Flags are checked before any path is resolved or any database is touched
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("argv", [
    [],
    ["--reset-demo-passwords"],
    ["--db-path", "{tmp}/cli.db"],
    ["--reset-demo-passwords", "--db-path", "{tmp}/cli.db"],
    ["--db-path", "{tmp}/cli.db", "--reset-demo-passwords"],
    ["--reset-demo-passwords", "--db-path", "{research}"],   # would fail path resolution if it got that far
])
def test_missing_opt_in_is_refused_before_any_path_or_database(tmp_path, monkeypatch, capsys, argv):
    from tests.test_marketplace_isolation import REPO_ROOT

    env_path = tmp_path / "env.db"
    monkeypatch.setenv("MARKETPLACE_DB_PATH", str(env_path))

    def untouchable(*args, **kwargs):
        raise AssertionError("the database or its path was touched")

    for name in ("init_db", "resolve_db_path", "transaction", "connect"):
        monkeypatch.setattr(db, name, untouchable)
    argv = [arg.format(tmp=tmp_path, research=REPO_ROOT / "data" / "marketplace.db") for arg in argv]
    with pytest.raises(SystemExit) as exit_info:
        demo_seed.main(argv)
    assert exit_info.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "--allow-demo-data" in captured.err
    if "--reset-demo-passwords" in argv:
        assert "--reset-demo-passwords" in captured.err
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------------
# First run
# ---------------------------------------------------------------------------

def test_first_run_gives_every_demo_profile_its_own_account(db_file, capsys):
    out, err = _seed(capsys)
    assert err == ""
    accounts = _accounts(db_file)
    assert sorted(accounts) == sorted(demo_seed.DEMO_WORKER_IDS)
    for definition in demo_seed.DEMO_WORKERS:
        account = accounts[definition["id"]]
        assert (account["role"], account["login_phone"], account["customer_id"]) == ("worker", definition["phone"], None)
        assert account["disabled_at"] is None and db.is_supported_password_hash(account["password_hash"])
    assert f"{len(demo_seed.DEMO_WORKERS)} demo accounts created, 0 already present, 0 reset." in out


def test_first_run_prints_each_new_random_password_exactly_once(db_file, capsys):
    out, _ = _seed(capsys)
    credentials = _credentials(out)
    assert sorted(credentials) == sorted(DEMO_PHONES)
    passwords = list(credentials.values())
    assert len(set(passwords)) == len(passwords)                       # never shared
    assert all(re.fullmatch(r"[A-Za-z0-9_-]{24}", p) for p in passwords)  # token_urlsafe(18)
    assert all(out.count(p) == 1 for p in passwords)
    with db.transaction(db_file) as conn:
        for phone, password in credentials.items():
            account = db.get_account_by_login_phone(conn, phone)
            assert auth.verify_password(account["password_hash"], password)
    text = _database_text(db_file)
    assert not any(password in text for password in passwords)          # only hashes are stored


def test_passwords_are_never_fixed_across_databases(tmp_path, monkeypatch, capsys):
    outs = []
    for name in ("a.db", "b.db"):
        monkeypatch.setenv("MARKETPLACE_DB_PATH", str(tmp_path / name))
        outs.append(_credentials(_seed(capsys)[0]))
    assert not set(outs[0].values()) & set(outs[1].values())


def test_printed_credentials_sign_in_through_the_ordinary_login(db_file, client, capsys):
    credentials = _credentials(_seed(capsys)[0])
    for definition in (demo_seed.DEMO_WORKERS[0], demo_seed.DEMO_WORKERS[-1]):
        response = _login(client, definition["phone"], credentials[definition["phone"]])
        assert response.status_code == 200
        body = response.get_json()
        assert body["account"]["role"] == "worker" and body["profile"]["id"] == definition["id"]
        assert client.get(f"{AUTH}/me").get_json() == body
    assert _login(client, DEMO_PHONES[0], "not the printed password").status_code == 401


def test_passwords_are_hashed_outside_the_write_lock(db_file, capsys, monkeypatch):
    real_hash = auth.hash_password
    probes = []

    def hash_while_probing(password):
        probe = sqlite3.connect(db_file, timeout=0)
        try:
            probe.execute("BEGIN IMMEDIATE")  # "database is locked" if the seed held the write lock
            probe.rollback()
            probes.append("unlocked")
        finally:
            probe.close()
        return real_hash(password)

    monkeypatch.setattr(auth, "hash_password", hash_while_probing)
    _seed(capsys)
    assert probes == ["unlocked"] * len(demo_seed.DEMO_WORKERS)


# ---------------------------------------------------------------------------
# Reruns and reset
# ---------------------------------------------------------------------------

def test_a_rerun_keeps_every_account_and_password_and_prints_none(db_file, capsys):
    _seed(capsys)
    before = _accounts(db_file)
    with db.transaction(db_file) as conn:
        workers_before = [dict(row) for row in conn.execute("SELECT * FROM worker ORDER BY id")]
    out, err = _seed(capsys)
    assert _accounts(db_file) == before
    assert "password=" not in out and err == ""
    assert f"0 demo accounts created, {len(demo_seed.DEMO_WORKERS)} already present, 0 reset." in out
    assert f"0 demo workers created, {len(demo_seed.DEMO_WORKERS)} already present" in out
    with db.transaction(db_file) as conn:
        assert [dict(row) for row in conn.execute("SELECT * FROM worker ORDER BY id")] == workers_before


def test_a_rerun_completes_a_run_that_stopped_after_the_profiles(db_file, capsys):
    # Profiles seeded, accounts not yet (e.g. an earlier run aborted).
    db.init_db(db_file)
    with db.transaction(db_file, immediate=True) as conn:
        demo_seed.seed_demo_workers(conn)
    out, _ = _seed(capsys)
    assert sorted(_credentials(out)) == sorted(DEMO_PHONES)
    assert sorted(_accounts(db_file)) == sorted(demo_seed.DEMO_WORKER_IDS)


def test_reset_gives_new_passwords_once_and_keeps_the_accounts(db_file, client, capsys):
    old = _credentials(_seed(capsys)[0])
    before = _accounts(db_file)
    out, err = _seed(capsys, "--reset-demo-passwords")
    new = _credentials(out)
    after = _accounts(db_file)
    assert err == "" and sorted(new) == sorted(DEMO_PHONES)
    assert f"0 demo accounts created, 0 already present, {len(demo_seed.DEMO_WORKERS)} reset." in out
    assert "Reset demo worker sign-ins" in out
    for worker_id, account in after.items():
        assert account["id"] == before[worker_id]["id"]
        assert account["password_hash"] != before[worker_id]["password_hash"]
    assert all(new[phone] != old[phone] and out.count(new[phone]) == 1 for phone in DEMO_PHONES)
    phone = DEMO_PHONES[0]
    assert _login(client, phone, old[phone]).status_code == 401
    assert _login(client, phone, new[phone]).status_code == 200


def test_reset_signs_the_demo_account_out_everywhere(db_file, client, capsys):
    credentials = _credentials(_seed(capsys)[0])
    phone = DEMO_PHONES[2]
    assert _login(client, phone, credentials[phone]).status_code == 200
    assert client.get(f"{AUTH}/me").status_code == 200
    _seed(capsys, "--reset-demo-passwords")
    assert client.get(f"{AUTH}/me").status_code == 401
    [session] = _sessions(db_file)
    assert session["revoked_at"] is not None


def test_reset_never_touches_a_non_demo_account(db_file, client, capsys):
    _seed(capsys)
    customer = _signup(client, {"role": "customer", "phone": "9800000000", "password": "a customer password",
                                "name": "Asha", "zone_id": "jayanagar"})
    lookalike = _signup(client, {**WORKER_SIGNUP, "phone": "9811111111", "name": demo_seed.DEMO_WORKERS[0]["name"],
                                 "bio": f"{demo_seed.DEMO_BIO_PREFIX} Rewiring, switchboard upgrades."})
    assert _login(client, "9811111111", WORKER_SIGNUP["password"]).status_code == 200  # a live session
    others = {lookalike["profile"]["id"], customer["profile"]["id"]}
    before = {key: value for key, value in _accounts(db_file).items() if key in others}
    sessions_before = _sessions(db_file)

    out, _ = _seed(capsys, "--reset-demo-passwords")
    assert "9811111111" not in out and "9800000000" not in out
    assert {key: value for key, value in _accounts(db_file).items() if key in others} == before
    assert _sessions(db_file) == sessions_before
    assert client.get(f"{AUTH}/me").get_json()["profile"]["id"] == lookalike["profile"]["id"]


def test_a_disabled_demo_account_stays_disabled_after_reset(db_file, capsys):
    _seed(capsys)
    account_id = _accounts(db_file)[demo_seed.DEMO_WORKER_IDS[0]]["id"]
    with db.transaction(db_file) as conn:
        disabled_at = db.disable_account(conn, account_id, now=NOW)["disabled_at"]
    _seed(capsys, "--reset-demo-passwords")
    assert _accounts(db_file)[demo_seed.DEMO_WORKER_IDS[0]]["disabled_at"] == disabled_at


# ---------------------------------------------------------------------------
# Fail closed: ambiguity and failures change nothing
# ---------------------------------------------------------------------------

def test_a_demo_phone_registered_by_someone_else_aborts_the_whole_batch(db_file, client, capsys):
    squatter = _signup(client, {**WORKER_SIGNUP, "phone": DEMO_PHONES[2]})
    before = _accounts(db_file)
    out, err = _seed(capsys, code=1)
    assert "refusing to change demo accounts, nothing was changed" in err and DEMO_PHONES[2] in err
    assert "password=" not in out and "password=" not in err
    assert _accounts(db_file) == before                       # not one demo account, squatter untouched
    assert squatter["profile"]["id"] in before
    _seed(capsys, "--reset-demo-passwords", code=1)
    assert _accounts(db_file) == before


@pytest.mark.parametrize("tamper", [
    "UPDATE worker SET phone = '9899999999' WHERE id = :demo",                      # demo profile's phone edited
    "UPDATE worker SET bio = 'Edited by hand.' WHERE id = :demo",                     # no longer looks seeded
    "UPDATE account SET login_phone = '9877777777' WHERE worker_id = :demo",          # account phone diverged
])
def test_an_ambiguous_demo_account_aborts_reset_with_nothing_changed(db_file, client, capsys, tamper):
    credentials = _credentials(_seed(capsys)[0])
    assert _login(client, DEMO_PHONES[0], credentials[DEMO_PHONES[0]]).status_code == 200
    with db.transaction(db_file) as conn:
        conn.execute(tamper, {"demo": demo_seed.DEMO_WORKER_IDS[5]})
    before, sessions_before = _accounts(db_file), _sessions(db_file)
    out, err = _seed(capsys, "--reset-demo-passwords", code=1)
    assert demo_seed.DEMO_WORKER_IDS[5] in err and "password=" not in out + err
    assert _accounts(db_file) == before and _sessions(db_file) == sessions_before


@pytest.mark.parametrize("flags", [(), ("--reset-demo-passwords",)])
def test_a_database_failure_midway_leaves_no_partial_batch(db_file, capsys, monkeypatch, flags):
    db.init_db(db_file)
    if flags:
        _seed(capsys)
    before = _accounts(db_file)
    target = "set_account_password_hash" if flags else "create_account_for_existing_worker"
    real = getattr(db, target)
    calls = []

    def fail_on_the_fifth(*args, **kwargs):
        calls.append(1)
        if len(calls) == 5:
            raise sqlite3.OperationalError("disk I/O error")
        return real(*args, **kwargs)

    monkeypatch.setattr(db, target, fail_on_the_fifth)
    out, err = _seed(capsys, *flags, code=1)
    assert "nothing was changed" in err and "disk I/O" not in err and "password=" not in out + err
    assert len(calls) == 5 and _accounts(db_file) == before


def test_a_signup_racing_the_seed_aborts_it(db_file, capsys, monkeypatch):
    # Between the plan and the write, someone registers a demo phone: the
    # re-check under the write lock refuses (here as an unidentifiable
    # account) and writes nothing.
    real_hash = auth.hash_password
    raced = []

    def hash_and_race(password):
        if not raced:
            raced.append(1)
            with db.transaction(db_file, immediate=True) as conn:
                db.create_account_with_profile(
                    conn, role="customer", phone=DEMO_PHONES[7], password_hash=real_hash("someone else's pw"),
                    profile={"name": "Racer", "zone_id": "jayanagar"},
                )
        return real_hash(password)

    monkeypatch.setattr(auth, "hash_password", hash_and_race)
    out, err = _seed(capsys, code=1)
    assert "nothing was changed" in err and DEMO_PHONES[7] in err and "password=" not in out + err
    assert [a["login_phone"] for a in _accounts(db_file).values()] == [DEMO_PHONES[7]]  # only the racer


def test_a_concurrent_seed_run_changes_the_plan_and_this_run_writes_nothing(db_file, capsys, monkeypatch):
    # Another seed run creates one demo account between this run's plan and
    # its write: the plan re-read under the write lock differs ("existing"
    # instead of "create"), so this run aborts without writing anything.
    real_hash = auth.hash_password
    raced = []

    def hash_and_race(password):
        if not raced:
            raced.append(1)
            with db.transaction(db_file, immediate=True) as conn:
                db.create_account_for_existing_worker(
                    conn, worker_id=demo_seed.DEMO_WORKER_IDS[7], phone=DEMO_PHONES[7],
                    password_hash=real_hash("the other run's password"),
                )
        return real_hash(password)

    monkeypatch.setattr(auth, "hash_password", hash_and_race)
    out, err = _seed(capsys, code=1)
    assert "changed while seeding" in err and "password=" not in out + err
    assert list(_accounts(db_file)) == [demo_seed.DEMO_WORKER_IDS[7]]  # only the other run's account


# ---------------------------------------------------------------------------
# The two data-layer helpers
# ---------------------------------------------------------------------------

HASH = "pbkdf2:sha256:1$salt$0123456789abcdef"


@pytest.fixture
def seeded(db_file):
    db.init_db(db_file)
    with db.transaction(db_file, immediate=True) as conn:
        demo_seed.seed_demo_workers(conn)
    return db_file


def test_create_account_for_existing_worker_contract(seeded):
    worker_id, phone = demo_seed.DEMO_WORKER_IDS[0], DEMO_PHONES[0]
    with db.transaction(seeded) as conn, pytest.raises(RuntimeError, match="immediate"):
        db.create_account_for_existing_worker(conn, worker_id=worker_id, phone=phone, password_hash=HASH)
    with db.transaction(seeded, immediate=True) as conn:
        with pytest.raises(db.NotFound):
            db.create_account_for_existing_worker(conn, worker_id="no-such-worker", phone=phone, password_hash=HASH)
        with pytest.raises(db.ValidationError):
            db.create_account_for_existing_worker(conn, worker_id=worker_id, phone=phone, password_hash="plaintext pw")
        account = db.create_account_for_existing_worker(conn, worker_id=worker_id, phone=phone, password_hash=HASH)
        assert (account["role"], account["worker_id"], account["login_phone"]) == ("worker", worker_id, phone)
        with pytest.raises(db.Conflict) as twice:
            db.create_account_for_existing_worker(conn, worker_id=worker_id, phone=DEMO_PHONES[1], password_hash=HASH)
        assert twice.value.code == "profile_has_account"
        with pytest.raises(db.Conflict) as taken:
            db.create_account_for_existing_worker(
                conn, worker_id=demo_seed.DEMO_WORKER_IDS[1], phone=phone, password_hash=HASH,
            )
        assert taken.value.code == "phone_already_registered"


def test_set_account_password_hash_revokes_sessions_at_one_moment(seeded):
    with db.transaction(seeded, immediate=True) as conn:
        account = db.create_account_for_existing_worker(
            conn, worker_id=demo_seed.DEMO_WORKER_IDS[0], phone=DEMO_PHONES[0], password_hash=HASH,
        )
        for token in ("a", "b"):
            db.create_session(conn, account_id=account["id"], token_sha256=token * 64,
                              expires_at=NOW + timedelta(days=14), now=NOW)
        with pytest.raises(db.ValidationError):
            db.set_account_password_hash(conn, account["id"], password_hash="plaintext pw")
        with pytest.raises(db.NotFound):
            db.set_account_password_hash(conn, "no-such-account", password_hash=HASH)
        changed = db.set_account_password_hash(
            conn, account["id"], password_hash=HASH + "ff", now=NOW + timedelta(hours=1),
        )
        revoked = [row["revoked_at"] for row in conn.execute("SELECT revoked_at FROM auth_session")]
    assert changed["password_hash"] == HASH + "ff"
    assert revoked == [changed["updated_at"]] * 2 == [db._timestamp(NOW + timedelta(hours=1))] * 2


def test_no_route_can_attach_or_re_password_an_account():
    from tests.test_marketplace_isolation import REPO_ROOT

    routes = (REPO_ROOT / "marketplace" / "routes.py").read_text()
    assert "create_account_for_existing_worker" not in routes
    assert "set_account_password_hash" not in routes
