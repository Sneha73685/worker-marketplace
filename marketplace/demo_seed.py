"""
marketplace/demo_seed.py

DEVELOPMENT ONLY: a small, fixed set of fictional worker profiles so the
customer -> recommendation -> worker-inbox flow can be explored locally
(docs/marketplace.md, "Demo workers"). Never run on application startup;
run it explicitly, against a local development database only:

    python -m marketplace.demo_seed --allow-demo-data                 # MARKETPLACE_DB_PATH or instance/marketplace.db
    python -m marketplace.demo_seed --allow-demo-data --db-path X.db  # another marketplace database

Without --allow-demo-data it refuses (exit status 2) before touching any
database. The flag guards against running it by accident; it does not make
seeding a shared or production database safe -- demo ids are public.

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
import sys
import uuid

from marketplace import db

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


ALLOW_FLAG = "--allow-demo-data"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Seed fictional demo workers into a development marketplace database.")
    parser.add_argument("--db-path", help="marketplace database (default: MARKETPLACE_DB_PATH or instance/marketplace.db)")
    parser.add_argument(
        ALLOW_FLAG, action="store_true",
        help="required: confirm the target is a local development database (demo worker ids are public)",
    )
    args = parser.parse_args(argv)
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


if __name__ == "__main__":
    main()
