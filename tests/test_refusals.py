"""Protect the refusal definitions, interval math, and agency summary rules."""
import math

import pandas as pd
import pytest

from deportation.refusals import (
    DECLINED, NO_OUTCOME, fisher_p_vs_reference, lift_reason_bullets, outcome_group, summarize_agencies, wilson_interval,
)


def test_outcome_groups_separate_declines_from_ice_side_reasons_and_blanks():
    assert outcome_group(DECLINED) == "Declined by agency"
    assert outcome_group("Booked into Detention") == "Booked into ICE custody"
    assert outcome_group("Prosecutorial Discretion") == "Withdrawn by ICE"
    assert outcome_group("Insufficient Notice to ICE") == "Insufficient notice to ICE"
    assert outcome_group(None) == NO_OUTCOME
    assert outcome_group("  ") == NO_OUTCOME
    assert outcome_group(float("nan")) == NO_OUTCOME
    assert outcome_group("A brand new ICE reason") == "Other lift reason"


def test_wilson_interval_bounds_and_empty_case():
    lo, hi = wilson_interval(0, 263)
    assert lo == 0.0 and 0.01 < hi < 0.02
    lo, hi = wilson_interval(41, 92)
    assert lo < 41 / 92 < hi
    assert all(math.isnan(v) for v in wilson_interval(0, 0))


def test_fisher_detects_a_large_difference_and_ignores_empty_groups():
    assert fisher_p_vs_reference(41, 92, 1, 263) < 0.001
    assert math.isnan(fisher_p_vs_reference(0, 0, 1, 263))


def _requests(spec):
    rows = []
    for agency, outcomes in spec.items():
        for i, group in enumerate(outcomes):
            rows.append(dict(request_id=f"{agency}-{i}", agency_name=agency, unique_identifier=f"{agency}-{i}",
                             outcome_group=group, is_declined=group == "Declined by agency"))
    return pd.DataFrame(rows)


def test_summary_reports_three_denominators_and_reference_test():
    frame = _requests({
        "Ref": ["Booked into ICE custody"] * 9 + ["Declined by agency"],
        "Other": ["Declined by agency"] * 3 + ["Booked into ICE custody"] + [NO_OUTCOME] * 4,
    })
    out = summarize_agencies(frame, "Ref").set_index("agency_name")
    assert out.loc["Other", "declined_share_all"] == pytest.approx(37.5)
    assert out.loc["Other", "declined_share_resolved"] == pytest.approx(75.0)
    assert out.loc["Other", "declined_share_decided"] == pytest.approx(75.0)
    assert math.isnan(out.loc["Ref", "fisher_p_vs_reference"])
    assert out.loc["Other", "fisher_p_vs_reference"] == pytest.approx(fisher_p_vs_reference(3, 8, 1, 10))


def test_summary_requires_the_reference_agency():
    with pytest.raises(ValueError, match="no requests"):
        summarize_agencies(_requests({"Other": ["Declined by agency"]}), "Ref")


def test_lift_reason_bullets_name_each_reason_and_its_count():
    reasons = ["Detainer Declined by LEA", None, "Died", "Early Release", "Early Release"]
    requests = pd.DataFrame({"detainer_lift_reason": reasons, "outcome_group": [outcome_group(r) for r in reasons]})

    assert lift_reason_bullets(requests).splitlines() == [
        "- **Declined by agency**: 1 request. ICE's lift reason: `Detainer Declined by LEA` (1).",
        "- **Released or no longer in custody**: 3 requests. ICE's lift reason: `Early Release` (2), `Died` (1).",
        "- **No outcome recorded**: 1 request. ICE's lift reason: blank (1).",
    ]
