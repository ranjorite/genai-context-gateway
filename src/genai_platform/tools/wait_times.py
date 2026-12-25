"""Custom Python tool simulating live hospital wait times with ABAC state scoping."""

from __future__ import annotations

import hashlib
import random
from typing import Any

from genai_platform.rag.sql_store import StructuredSQLStore


def _authorized_hospitals(
    sql_store: StructuredSQLStore,
    allowed_states: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Fetch authorized hospital names and states from the structured store."""
    res = sql_store.execute_scoped_query(
        "SELECT hospital_name, hospital_state FROM hospitals ORDER BY hospital_name",
        allowed_states=allowed_states,
        limit=200,
    )
    return res.rows


def _simulated_minutes(hospital_name: str) -> int:
    """Deterministic-per-name or bounded simulated wait time in minutes."""
    digest = hashlib.sha256(hospital_name.lower().encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest[:4], "little"))
    return rng.randint(5, 240)


def get_current_wait_times(
    hospital: str,
    sql_store: StructuredSQLStore,
    allowed_states: list[str] | None = None,
) -> dict[str, Any]:
    """Return current wait time for a specific hospital if authorized."""
    hospitals = _authorized_hospitals(sql_store, allowed_states)
    lookup = {h["hospital_name"].lower(): h for h in hospitals}
    key = hospital.strip().lower()

    if key not in lookup:
        return {
            "found": False,
            "hospital": hospital,
            "message": f"Hospital '{hospital}' not found or not accessible under your state policy.",
        }

    minutes = _simulated_minutes(lookup[key]["hospital_name"])
    hours, rem = divmod(minutes, 60)
    formatted = f"{hours} hours {rem} minutes" if hours > 0 else f"{rem} minutes"
    return {
        "found": True,
        "hospital": lookup[key]["hospital_name"],
        "state": lookup[key]["hospital_state"],
        "wait_minutes": minutes,
        "formatted_wait": formatted,
    }


def get_most_available_hospital(
    sql_store: StructuredSQLStore,
    allowed_states: list[str] | None = None,
) -> dict[str, Any]:
    """Find the authorized hospital with the shortest simulated wait time."""
    hospitals = _authorized_hospitals(sql_store, allowed_states)
    if not hospitals:
        return {"found": False, "message": "No authorized hospitals available."}

    ranked = sorted(
        (
            {
                "hospital": h["hospital_name"],
                "state": h["hospital_state"],
                "wait_minutes": _simulated_minutes(h["hospital_name"]),
            }
            for h in hospitals
        ),
        key=lambda item: item["wait_minutes"],
    )
    best = ranked[0]
    return {"found": True, **best}
