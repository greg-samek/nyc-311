"""Agency inference from article title text.

Shared between API routes so the server is the single source of truth for
which NYC agency a given service article routes to. The frontend renders
whatever the API returns; it never guesses agencies itself.
"""

from __future__ import annotations

import re


_AGENCY_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"fire|smoke|alarm", re.I), "FDNY"),
    (re.compile(r"housing|hpd|rent|tenant|building|parapet|permit|construction", re.I), "HPD/DOB"),
    (re.compile(r"sanitation|trash|recycl|collection|cleaning|dumping", re.I), "DSNY"),
    (re.compile(r"transport|transit|subway|bus|taxi|parking|street|sidewalk|bridge|tunnel|crane|permit", re.I), "DOT"),
    (re.compile(r"health|hiv|lead|k2|synthetic|mental|overdose", re.I), "DOHMH"),
    (re.compile(r"business|consumer|freelance|hotel|license|newsrack", re.I), "DCWP"),
    (re.compile(r"police|crime|domestic|prostitution|safety|violence|noise|noisy|loud", re.I), "NYPD"),
    (re.compile(r"tax|income|finance|fee", re.I), "DOF"),
    (re.compile(r"parks|recreation|events|culture", re.I), "DPR"),
    (re.compile(r"education|school|pre-k|head start", re.I), "DOE"),
    (re.compile(r"environment|air|water", re.I), "DEP"),
    (re.compile(r"court|jail|incarcerat|law", re.I), "Courts/DOC"),
    (re.compile(r"immigra|benefits|disability|voucher|volunteer|donate", re.I), "HRA/MOI"),
    (re.compile(r"pet|pest|wildlife|dog|cat|animal", re.I), "Health/DOHMH"),
]


def agency_for(title: str) -> str:
    """Return the most likely NYC agency initials for the given article title."""
    for pattern, agency in _AGENCY_RULES:
        if pattern.search(title):
            return agency
    return "311 General"