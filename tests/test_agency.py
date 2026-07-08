"""Unit tests for ``api.agency.agency_for``.

Pure, no DB, no network. Pins down the keyword → NYC agency mapping so
silent regressions (e.g. a rule added in one place shadowing another)
surface immediately.
"""

from __future__ import annotations

import pytest

from api.agency import agency_for


# (title, expected) pairs reflecting current (fixed) behavior. If a rule
# changes, update the expected value here — the test is the spec.
@pytest.mark.parametrize(
    "title,expected",
    [
        ("Noise Complaint", "NYPD"),
        ("Loud Music from Neighbor", "NYPD"),
        ("Recycling Collection Schedule", "DSNY"),
        ("Illegal Dumping", "DSNY"),
        ("Trash Collection", "DSNY"),
        ("Subway Delay", "DOT"),
        ("Sidewalk Repair", "DOT"),
        ("Lead Paint Hazards", "DOHMH"),
        ("HIV Testing", "DOHMH"),
        ("Freelance Worker Rights", "DCWP"),
        ("Hotel License", "DCWP"),
        ("Fire Alarm Permit", "FDNY"),
        ("Income Tax Filing", "DOF"),
        ("Park Events", "DPR"),
        ("Pre-K Enrollment", "DOE"),
        ("Air Quality Complaint", "DEP"),
        ("Immigration Services", "HRA/MOI"),
        ("Stray Dog", "Health/DOHMH"),
        ("Housing Maintenance Complaint", "HPD/DOB"),
        ("Tenant Rent Dispute", "HPD/DOB"),
        ("Building Permit Application", "HPD/DOB"),
        ("Something Completely Unrelated", "311 General"),
    ],
)
def test_agency_for_known_titles(title: str, expected: str) -> None:
    assert agency_for(title) == expected


@pytest.mark.parametrize("title", ["", "   ", "random words here"])
def test_agency_for_unrelated_falls_to_general(title: str) -> None:
    assert agency_for(title) == "311 General"


def test_agency_for_fdny_beats_hpd_dob_on_fire_permit() -> None:
    # "fire" matches FDNY, "permit" matches HPD/DOB and DOT. FDNY is now
    # checked first so fire-related permits route correctly.
    assert agency_for("Fire Alarm Permit") == "FDNY"


def test_agency_for_construction_permit_still_hpd_dob() -> None:
    # No fire/smoke/alarm keyword, so HPD/DOB (construction) wins.
    assert agency_for("Construction Permit") == "HPD/DOB"


def test_agency_for_case_insensitive() -> None:
    assert agency_for("NOISE COMPLAINT") == "NYPD"
    assert agency_for("recycling") == "DSNY"


def test_agency_for_matches_inside_longer_text() -> None:
    # The regex uses .search, not .fullmatch, so keywords match mid-string.
    assert agency_for("How do I report a noisy neighbor at 2am?") == "NYPD"
    assert agency_for("Where can I drop off my recycling this week?") == "DSNY"
    assert agency_for("There is a broken subway signal nearby") == "DOT"