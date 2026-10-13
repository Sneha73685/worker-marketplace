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
NAME_MAX_LENGTH = 100
BIO_MAX_LENGTH = 1000
# Marketplace M9 ratings: an integer score on the 1-5 scale and an optional
# short comment.
RATING_SCORE_MIN = 1
RATING_SCORE_MAX = 5
RATING_COMMENT_MAX_LENGTH = 500
# What a comment is trimmed of: everything str.strip() removes, plus U+FEFF
# (the byte-order mark), which JavaScript's trim() also removes. So no
# stored comment is blank to the frontend either -- a BOM-only comment would
# otherwise be stored, then refused by every client that reads it.
RATING_COMMENT_TRIM = "".join(c for c in map(chr, range(0x3001)) if c.isspace()) + "\ufeff"
# Upper bounds keep values realistic and inside SQLite's 64-bit INTEGER.
# The farthest pair of zones in config/zones.yaml is ~38 km by the candidate
# filter's distance (haversine x detour 1.3), so 50 km covers the whole city.
SERVICE_RADIUS_KM_MAX = 50
YEARS_EXPERIENCE_MAX = 60
PRICE_MAX = 100_000  # rupees per visit
BUDGET_MAX = 1_000_000  # rupees
# 10-15 ASCII digits, optional leading "+"; spaces and hyphens between
# digits are allowed. [0-9], not \d: \d also matches other scripts' digits
# (fullwidth, Devanagari, ...), which would let one number register as
# several distinct login phones. Not a carrier check -- phone verification
# arrives with identity.
_PHONE_PATTERN = re.compile(r"\+?[0-9]{10,15}")
_PHONE_SEPARATORS = re.compile(r"[ -]")

ROLES = ("customer", "worker")
# Length is the only password rule (no composition rules); the maximum also
# bounds the work a single hash costs.
PASSWORD_MIN_LENGTH = 12
PASSWORD_MAX_LENGTH = 128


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


def require_text(field: str, value, *, max_length: int | None = None) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{field} must be a non-empty string")
    if max_length is not None and len(value) > max_length:
        raise ValidationError(f"{field} must be at most {max_length} characters")
    require_encodable(field, value)


def require_int(field: str, value, *, minimum: int = 0, maximum: int, nullable: bool = False) -> None:
    if value is None and nullable:
        return
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise ValidationError(f"{field} must be an integer from {minimum} to {maximum}, got {value!r}")


def require_phone(value) -> None:
    if canonical_login_phone(value) is None:
        raise ValidationError(f"phone must be 10-15 digits (optional leading +), got {value!r}")


def canonical_login_phone(value) -> str | None:
    """The account login form of a phone: surrounding whitespace, spaces and
    hyphens removed, a leading "+" kept, no country code inferred (so
    "+919800000000" and "9800000000" are different logins). None if it is
    not a valid phone. Normalizing proves nothing about who owns it."""
    if not isinstance(value, str):
        return None
    canonical = _PHONE_SEPARATORS.sub("", value.strip())
    return canonical if _PHONE_PATTERN.fullmatch(canonical) else None


def normalize_login_phone(value) -> str:
    """canonical_login_phone, raising ValidationError for an invalid phone."""
    require_phone(value)
    return canonical_login_phone(value)


def require_role(value) -> None:
    if value not in ROLES:
        raise ValidationError(f"role must be one of {list(ROLES)}, got {value!r}")


def validate_password(value) -> None:
    """A password as typed: never trimmed or normalized."""
    if not isinstance(value, str):
        raise ValidationError("password must be a string")
    if not PASSWORD_MIN_LENGTH <= len(value) <= PASSWORD_MAX_LENGTH:
        raise ValidationError(f"password must be {PASSWORD_MIN_LENGTH} to {PASSWORD_MAX_LENGTH} characters")
    require_encodable("password", value)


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
    require_text("name", worker["name"], max_length=NAME_MAX_LENGTH)
    require_phone(worker["phone"])
    require_zone(worker["zone_id"])
    require_category(worker["category_id"])
    radius = worker["service_radius_km"]
    if (isinstance(radius, bool) or not isinstance(radius, (int, float)) or not math.isfinite(radius)
            or not 0 < radius <= SERVICE_RADIUS_KM_MAX):
        raise ValidationError(f"service_radius_km must be a number above 0 and at most {SERVICE_RADIUS_KM_MAX}, got {radius!r}")
    require_int("years_experience", worker["years_experience"], maximum=YEARS_EXPERIENCE_MAX)
    # >= 1, not >= 0: the frozen recommender's price_fit divides by price.
    require_int("price", worker["price"], minimum=1, maximum=PRICE_MAX)
    if worker["bio"] is not None and not isinstance(worker["bio"], str):
        raise ValidationError("bio must be a string or null")
    if worker["bio"] is not None:
        if len(worker["bio"]) > BIO_MAX_LENGTH:
            raise ValidationError(f"bio must be at most {BIO_MAX_LENGTH} characters")
        require_encodable("bio", worker["bio"])
    if worker["verification_status"] not in VERIFICATION_STATUSES:
        raise ValidationError(f"verification_status must be one of {list(VERIFICATION_STATUSES)}, got {worker['verification_status']!r}")
    if worker["availability"] not in AVAILABILITIES:
        raise ValidationError(f"availability must be one of {list(AVAILABILITIES)}, got {worker['availability']!r}")
    require_worker_skills(skills)


def validate_customer(customer: dict) -> None:
    require_text("name", customer["name"], max_length=NAME_MAX_LENGTH)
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
    require_int("budget", request["budget"], maximum=BUDGET_MAX, nullable=True)
    if request["urgency"] is not None and request["urgency"] not in URGENCIES:
        raise ValidationError(f"urgency must be one of {list(URGENCIES)} or null, got {request['urgency']!r}")


def validate_rating_score(score) -> None:
    """An integer from 1 to 5; booleans are refused (bool is an int)."""
    require_int("score", score, minimum=RATING_SCORE_MIN, maximum=RATING_SCORE_MAX)


def normalize_rating_comment(comment) -> str | None:
    """The comment as stored: None stays None; a string loses its
    surrounding whitespace and must then be 1-500 characters. A blank
    comment is refused rather than stored as None."""
    if comment is None:
        return None
    require_text("comment", comment)
    normalized = comment.strip(RATING_COMMENT_TRIM)
    if not normalized:
        raise ValidationError("comment must be a non-empty string")
    if len(normalized) > RATING_COMMENT_MAX_LENGTH:
        raise ValidationError(f"comment must be at most {RATING_COMMENT_MAX_LENGTH} characters")
    return normalized
