"""
marketplace/validation.py

Field rules for marketplace records. config/taxonomy.yaml and
config/zones.yaml are the source of truth, read directly here -- the
marketplace does not import simulator code.

Worker skills may be any taxonomy `sub_skills` id or any `bridge_skills` id.
Bridge skills are how the taxonomy (and later the recommender's candidate
filter) lets a worker qualify for categories beyond their primary
`category_id`, so they are legitimate worker skills.
"""

from __future__ import annotations

import math
import re
from functools import cache
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
TAXONOMY_PATH = REPO_ROOT / "config" / "taxonomy.yaml"
ZONES_PATH = REPO_ROOT / "config" / "zones.yaml"

VERIFICATION_STATUSES = ("unverified", "verified")
AVAILABILITIES = ("available", "unavailable")
# A customer's urgency, in the simulator's own three ordinal levels
# (simulator/task_gen.py URGENCY_LEVELS 1/2/3: "No rush." / "Would like this
# handled soon." / "Need this urgently.") so a later recommender adapter can
# map them one-to-one.
URGENCIES = ("flexible", "soon", "urgent")
DESCRIPTION_MAX_LENGTH = 1000
# 10-15 digits, optional leading "+"; spaces and hyphens between digits are
# allowed. Not a carrier check -- phone verification arrives with identity.
_PHONE_PATTERN = re.compile(r"\+?\d{10,15}")


class ValidationError(ValueError):
    """Marketplace input that breaks a field rule."""


@cache
def _reference() -> dict:
    taxonomy = yaml.safe_load(TAXONOMY_PATH.read_text()) or {}
    zones = yaml.safe_load(ZONES_PATH.read_text()) or {}
    sub_skills = frozenset(s["skill_id"] for s in taxonomy.get("sub_skills") or [])
    bridge_skills = frozenset(b["skill_id"] for b in taxonomy.get("bridge_skills") or [])
    return {
        "categories": frozenset(c["category_id"] for c in taxonomy.get("categories") or []),
        "worker_skills": sub_skills | bridge_skills,
        "zones": frozenset(z["zone_id"] for z in zones.get("zones") or []),
    }


def require_encodable(field: str, value: str) -> None:
    """JSON can carry an unpaired UTF-16 surrogate ("\\ud800") that Python
    decodes but SQLite cannot store as UTF-8 text; reject it here rather
    than let the insert fail."""
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise ValidationError(f"{field} contains characters that are not valid Unicode text") from None


def require_text(field: str, value) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{field} must be a non-empty string")
    require_encodable(field, value)


def require_int(field: str, value, *, minimum: int = 0, nullable: bool = False) -> None:
    if value is None and nullable:
        return
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValidationError(f"{field} must be an integer >= {minimum}, got {value!r}")


def require_phone(value) -> None:
    if not isinstance(value, str) or not _PHONE_PATTERN.fullmatch(re.sub(r"[ -]", "", value.strip())):
        raise ValidationError(f"phone must be 10-15 digits (optional leading +), got {value!r}")


def require_zone(value) -> None:
    if value not in _reference()["zones"]:
        raise ValidationError(f"zone_id {value!r} is not a zone in config/zones.yaml")


def require_category(value, *, nullable: bool = False) -> None:
    if value is None and nullable:
        return
    if value not in _reference()["categories"]:
        raise ValidationError(f"category_id {value!r} is not a category in config/taxonomy.yaml")


def require_worker_skills(skills) -> None:
    if not isinstance(skills, (list, tuple)) or not all(isinstance(s, str) for s in skills):
        raise ValidationError("skills must be a list of skill ids")
    unknown = sorted(set(skills) - _reference()["worker_skills"])
    if unknown:
        raise ValidationError(
            f"unknown skill(s) {unknown}; skills must be sub_skills or bridge_skills in config/taxonomy.yaml"
        )


def validate_worker(worker: dict, skills) -> None:
    """The complete worker state (every WORKER_FIELDS value) plus its skills."""
    require_text("name", worker["name"])
    require_phone(worker["phone"])
    require_zone(worker["zone_id"])
    require_category(worker["category_id"])
    radius = worker["service_radius_km"]
    if isinstance(radius, bool) or not isinstance(radius, (int, float)) or not math.isfinite(radius) or radius <= 0:
        raise ValidationError(f"service_radius_km must be a positive number, got {radius!r}")
    require_int("years_experience", worker["years_experience"])
    # >= 1, not >= 0: the frozen recommender's price_fit divides by price.
    require_int("price", worker["price"], minimum=1)
    if worker["bio"] is not None and not isinstance(worker["bio"], str):
        raise ValidationError("bio must be a string or null")
    if worker["bio"] is not None:
        require_encodable("bio", worker["bio"])
    if worker["verification_status"] not in VERIFICATION_STATUSES:
        raise ValidationError(f"verification_status must be one of {list(VERIFICATION_STATUSES)}, got {worker['verification_status']!r}")
    if worker["availability"] not in AVAILABILITIES:
        raise ValidationError(f"availability must be one of {list(AVAILABILITIES)}, got {worker['availability']!r}")
    require_worker_skills(skills)


def validate_customer(customer: dict) -> None:
    require_text("name", customer["name"])
    require_phone(customer["phone"])
    require_zone(customer["zone_id"])


def validate_service_request(request: dict) -> None:
    """The client-editable request fields: description, zone_id,
    category_id, budget, urgency."""
    require_text("description", request["description"])
    if len(request["description"]) > DESCRIPTION_MAX_LENGTH:
        raise ValidationError(f"description must be at most {DESCRIPTION_MAX_LENGTH} characters")
    require_zone(request["zone_id"])
    require_category(request["category_id"], nullable=True)
    require_int("budget", request["budget"], nullable=True)
    if request["urgency"] is not None and request["urgency"] not in URGENCIES:
        raise ValidationError(f"urgency must be one of {list(URGENCIES)} or null, got {request['urgency']!r}")
