"""
marketplace/demo_seed.py

DEVELOPMENT ONLY: a small, fixed set of fictional worker profiles so the
customer -> recommendation -> worker-inbox flow can be explored locally
(docs/marketplace.md, "Demo workers"). Never run on application startup;
run it explicitly, against a local development database only:

    python -m marketplace.demo_seed --allow-demo-data                 # MARKETPLACE_DB_PATH or instance/marketplace.db
    python -m marketplace.demo_seed --allow-demo-data --db-path X.db  # another marketplace database
    python -m marketplace.demo_seed --allow-demo-data --reset-demo-passwords

Without --allow-demo-data it refuses (exit status 2) before touching any
database -- and so does --reset-demo-passwords without it. The flag guards
against running it by accident; it does not make seeding a shared or
production database safe -- demo ids and phones are public.

Demo accounts: every demo profile also gets an ordinary worker account (its
fictional phone as the login phone), so a demo worker signs in through the
normal POST /api/marketplace/auth/login -- there is no demo login path. Each
NEW account gets its own random password, printed once on stdout and never
stored anywhere but as its hash. A rerun leaves existing accounts and their
passwords alone; --reset-demo-passwords gives every demo account a fresh
random password (printed once) and signs it out everywhere. Only accounts
positively identified as a demo profile's own are created or reset; anything
ambiguous aborts the whole batch with nothing changed (see _demo_account_plan).

Every profile is fictional: names are invented, phone numbers are the
obviously-unreal 000000xxxx range, and every bio starts with DEMO_BIO_PREFIX
(the schema has no "demo" column). Ids are UUID5s derived from a fixed slug,
so the same profile always has the same id in every database.

Idempotent and additive: a profile whose id already exists is left exactly
as it is (even if it was edited since), and no other customer, worker,
request or recommendation is read, changed or deleted. Profiles go through
db.create_worker, so the normal validation applies. Nothing here touches
the recommender: these workers are ranked like any other.
"""

from __future__ import annotations

import argparse
import secrets
import sqlite3
import sys
import uuid

from marketplace import auth, db
from marketplace.validation import canonical_login_phone

DEMO_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "worker-marketplace/demo-workers")
DEMO_BIO_PREFIX = "Demo profile (fictional development data)."


def demo_worker_id(slug: str) -> str:
    return str(uuid.uuid5(DEMO_NAMESPACE, slug))


# slug, name, zone, radius km, category, years, price (₹/visit), skills,
# verification, availability, bio. Radii are chosen against the frozen
# candidate filter (haversine x detour_factor 1.3 <= radius) so that each
# category has eligible workers for requests in or near its workers' zones.
_PROFILES = (
    ("electrician-koramangala", "Arjun Rao", "koramangala", 8, "electrical", 9, 450,
     ("electrical_wiring", "electrical_switchboard", "electrical_fault_finding"), "verified", "available",
     "Rewiring, switchboard upgrades and tracing tripping circuits in apartments."),
    ("electrician-btm", "Meera Pillai", "btm_layout", 7, "electrical", 4, 350,
     ("electrical_lighting", "electrical_fan_ac_install"), "unverified", "available",
     "Ceiling fans, light fittings and split-AC point installation."),
    ("electrician-malleswaram", "Suresh Gowda", "malleswaram", 9, "electrical", 12, 550,
     ("electrical_wiring", "electrical_fault_finding"), "verified", "available",
     "Older-home wiring, earthing checks and fault finding."),
    ("electrician-indiranagar", "Farhan Sheikh", "indiranagar", 10, "electrical", 6, 500,
     ("electrical_switchboard", "electrical_lighting"), "unverified", "unavailable",
     "Currently not taking jobs -- shows that unavailable workers are never recommended."),
    ("plumber-marathahalli", "Ramesh Naik", "marathahalli", 10, "plumbing", 7, 400,
     ("plumbing_leak_repair", "plumbing_pipe_fitting"), "verified", "available",
     "Leaking pipes, concealed line repairs and new pipe runs."),
    ("plumber-whitefield", "Kavya Reddy", "whitefield", 9, "plumbing", 3, 300,
     ("plumbing_drainage", "plumbing_fixture_install"), "unverified", "available",
     "Blocked drains, taps, mixers and sink fittings."),
    ("plumber-hsr", "Imran Khan", "hsr_layout", 8, "plumbing", 11, 500,
     ("plumbing_water_heater", "plumbing_leak_repair"), "verified", "available",
     "Geyser installation and servicing; bathroom leak repairs."),
    ("plumber-jayanagar", "Lakshmi Iyer", "jayanagar", 7, "plumbing", 5, 380,
     ("plumbing_pipe_fitting", "plumbing_drainage"), "unverified", "available",
     "Pipe fitting and drainage work for independent houses."),
    ("carpenter-jayanagar", "Mohan Das", "jayanagar", 8, "carpentry", 8, 450,
     ("carpentry_furniture_repair", "carpentry_polish_finish"), "verified", "available",
     "Furniture repair, re-polishing and hinge or drawer fixes."),
    ("carpenter-rajajinagar", "Nandini Shetty", "rajajinagar", 8, "carpentry", 6, 420,
     ("carpentry_door_window", "carpentry_custom_fitting"), "unverified", "available",
     "Door and window alignment, wardrobe and shelf fitting."),
    ("painter-basavanagudi", "Prakash Kulkarni", "basavanagudi", 8, "painting", 10, 600,
     ("painting_interior_wall", "painting_surface_prep", "bridge_general_handyman"), "verified", "available",
     "Interior repainting and wall prep; also takes small carpentry handyman jobs."),
    ("painter-indiranagar", "Divya Menon", "indiranagar", 10, "painting", 5, 550,
     ("painting_interior_wall", "painting_exterior_wall", "painting_waterproofing"), "unverified", "available",
     "Interior and exterior painting, terrace waterproofing."),
    ("cleaner-hsr", "Sunita Bai", "hsr_layout", 8, "cleaning", 3, 250,
     ("cleaning_deep_clean", "cleaning_kitchen_bathroom"), "unverified", "available",
     "Full-home deep cleaning, kitchens and bathrooms."),
    ("cleaner-koramangala", "Joseph D'Souza", "koramangala", 6, "cleaning", 6, 300,
     ("cleaning_sofa_upholstery", "cleaning_deep_clean"), "verified", "available",
     "Sofa and upholstery shampooing, move-in deep cleans."),
    ("appliance-rajajinagar", "Vinod Hegde", "rajajinagar", 8, "appliance_repair", 7, 400,
     ("appliance_washing_machine", "appliance_refrigerator"), "verified", "available",
     "Washing machine and refrigerator repair, all major brands."),
    ("appliance-koramangala", "Asha Fernandes", "koramangala", 9, "appliance_repair", 4, 350,
     ("appliance_microwave", "appliance_fault_diagnosis", "bridge_basic_electrical_fault_finding"),
     "unverified", "available",
     "Microwave and small-appliance faults; basic electrical fault finding."),
)

DEMO_WORKERS = tuple(
    {
        "id": demo_worker_id(slug),
        "name": name,
        "phone": f"000000{index:04d}",
        "zone_id": zone_id,
        "service_radius_km": radius,
        "category_id": category_id,
        "years_experience": years,
        "price": price,
        "skills": list(skills),
        "verification_status": verification,
        "availability": availability,
        "bio": f"{DEMO_BIO_PREFIX} {bio}",
    }
    for index, (slug, name, zone_id, radius, category_id, years, price, skills, verification, availability, bio)
    in enumerate(_PROFILES, start=1)
)
DEMO_WORKER_IDS = tuple(worker["id"] for worker in DEMO_WORKERS)


def seed_demo_workers(conn) -> dict:
    """Insert every demo profile that is not there yet, inside the caller's
    transaction. Returns {"created": [ids], "existing": [ids]}."""
    created, existing = [], []
    for profile in DEMO_WORKERS:
        if db.get_worker(conn, profile["id"]) is not None:
            existing.append(profile["id"])
            continue
        fields = {key: value for key, value in profile.items() if key != "id"}
        db.create_worker(conn, worker_id=profile["id"], **fields)
        created.append(profile["id"])
    return {"created": created, "existing": existing}


def list_demo_workers(conn) -> list[dict]:
    """The demo profiles present in this database, in DEMO_WORKERS order.
    Any worker not seeded here is never returned."""
    return [worker for worker in (db.get_worker(conn, worker_id) for worker_id in DEMO_WORKER_IDS) if worker]


# ---------------------------------------------------------------------------
# Demo accounts
# ---------------------------------------------------------------------------

# secrets.token_urlsafe(18): 144 random bits, 24 characters -- inside the
# 12-128 character password rule.
DEMO_PASSWORD_BYTES = 18


class DemoAccountError(RuntimeError):
    """The demo accounts cannot be created or reset safely; nothing was changed."""


def _demo_account_plan(conn, *, reset: bool) -> list[tuple[dict, str, str | None]]:
    """What to do for each demo profile: (definition, "create" | "existing" |
    "reset", account id or None). A demo account is positively identified
    only when ALL of these hold, otherwise DemoAccountError (fail closed):

    - the profile has one of the fixed demo ids (POST /workers can never
      choose an id, so only this seed creates them) and still looks seeded:
      its phone is the demo phone and its bio starts with DEMO_BIO_PREFIX;
    - the account that owns that profile and the account registered under
      the demo phone are the same account -- or neither exists (create).

    So an account someone registered under a demo phone, a demo profile
    whose phone was edited, or an account whose login phone differs from
    its demo profile's all stop the batch: nothing is claimed, created or
    reset by guessing. Accounts of any other profile are never read here."""
    plan = []
    for definition in DEMO_WORKERS:
        worker_id, phone = definition["id"], definition["phone"]
        worker = db.get_worker(conn, worker_id)
        if worker is None:
            raise DemoAccountError(f"demo worker {worker_id} is missing")
        if canonical_login_phone(worker["phone"]) != phone or not (worker["bio"] or "").startswith(DEMO_BIO_PREFIX):
            raise DemoAccountError(
                f"demo worker {worker_id} no longer matches its seeded profile (phone or bio changed)"
            )
        by_profile = db.get_account_for_profile(conn, "worker", worker_id)
        by_phone = db.get_account_by_login_phone(conn, phone)
        if by_profile is None and by_phone is None:
            plan.append((definition, "create", None))
        elif by_profile is not None and by_phone is not None and by_profile["id"] == by_phone["id"]:
            plan.append((definition, "reset" if reset else "existing", by_profile["id"]))
        else:
            raise DemoAccountError(
                f"the account for demo worker {worker_id} cannot be identified safely: its phone {phone} "
                "or its profile belongs to a different account"
            )
    return plan


def _plan_key(plan) -> list[tuple[str, str, str | None]]:
    return [(definition["id"], action, account_id) for definition, action, account_id in plan]


def seed_demo_accounts(db_path=None, *, reset: bool = False) -> dict:
    """Create (and, with `reset`, re-password) the demo workers' accounts.
    Returns {"created": [credential], "existing": [worker ids], "reset":
    [credential]}, a credential being {"worker_id", "name", "phone",
    "password"} -- the only place a generated password ever exists in
    plaintext, for the caller to print once.

    The plan is read first; passwords are generated and hashed outside any
    lock; then, in ONE immediate transaction, the plan is re-read and must
    be unchanged (else DemoAccountError, nothing written) and every account
    is created or reset. Any failure rolls the whole batch back. Resetting
    revokes every session of the account (db.set_account_password_hash)."""
    with db.transaction(db_path) as conn:
        plan = _demo_account_plan(conn, reset=reset)
    passwords = {
        definition["id"]: secrets.token_urlsafe(DEMO_PASSWORD_BYTES)
        for definition, action, _ in plan if action in ("create", "reset")
    }
    hashes = {worker_id: auth.hash_password(password) for worker_id, password in passwords.items()}

    created, existing, was_reset = [], [], []
    with db.transaction(db_path, immediate=True) as conn:
        if _plan_key(_demo_account_plan(conn, reset=reset)) != _plan_key(plan):
            raise DemoAccountError("the demo accounts changed while seeding; rerun the command")
        for definition, action, account_id in plan:
            worker_id = definition["id"]
            credential = {
                "worker_id": worker_id, "name": definition["name"], "phone": definition["phone"],
                "password": passwords.get(worker_id),
            }
            if action == "create":
                db.create_account_for_existing_worker(
                    conn, worker_id=worker_id, phone=definition["phone"], password_hash=hashes[worker_id],
                )
                created.append(credential)
            elif action == "reset":
                db.set_account_password_hash(conn, account_id, password_hash=hashes[worker_id])
                was_reset.append(credential)
            else:
                existing.append(worker_id)
    return {"created": created, "existing": existing, "reset": was_reset}


ALLOW_FLAG = "--allow-demo-data"
RESET_FLAG = "--reset-demo-passwords"


def _print_credentials(heading: str, credentials: list[dict]) -> None:
    if not credentials:
        return
    print(f"{heading} -- shown once, stored nowhere; for local development only:")
    for credential in credentials:
        print(f"  phone={credential['phone']} password={credential['password']} ({credential['name']})")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Seed fictional demo workers into a development marketplace database.")
    parser.add_argument("--db-path", help="marketplace database (default: MARKETPLACE_DB_PATH or instance/marketplace.db)")
    parser.add_argument(
        ALLOW_FLAG, action="store_true",
        help="required: confirm the target is a local development database (demo worker ids are public)",
    )
    parser.add_argument(
        RESET_FLAG, action="store_true",
        help=f"give every demo account a new random password and sign it out everywhere (needs {ALLOW_FLAG})",
    )
    args = parser.parse_args(argv)
    if args.reset_demo_passwords and not args.allow_demo_data:
        print(f"refusing to reset demo passwords: {RESET_FLAG} needs {ALLOW_FLAG} as well.", file=sys.stderr)
        raise SystemExit(2)
    if not args.allow_demo_data:
        print(
            f"refusing to seed: demo seeding needs explicit opt-in. Rerun with {ALLOW_FLAG} against a local "
            "development database only -- never a shared or production one.",
            file=sys.stderr,
        )
        raise SystemExit(2)

    path = db.init_db(args.db_path)
    with db.transaction(args.db_path, immediate=True) as conn:
        result = seed_demo_workers(conn)
    print(f"{path}: {len(result['created'])} demo workers created, {len(result['existing'])} already present.")

    try:
        accounts = seed_demo_accounts(args.db_path, reset=args.reset_demo_passwords)
    except (DemoAccountError, db.Conflict, db.NotFound) as exc:
        print(f"refusing to change demo accounts, nothing was changed: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
    except sqlite3.Error:
        print("demo accounts could not be written (database error); nothing was changed.", file=sys.stderr)
        raise SystemExit(1) from None
    print(
        f"{len(accounts['created'])} demo accounts created, {len(accounts['existing'])} already present, "
        f"{len(accounts['reset'])} reset."
    )
    _print_credentials("New demo worker sign-ins", accounts["created"])
    _print_credentials("Reset demo worker sign-ins (every previous session was signed out)", accounts["reset"])


if __name__ == "__main__":
    main()
