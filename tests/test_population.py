import pandas as pd
import pytest

from deportation.population import audit_population_coverage


def test_population_audit_identifies_complete_months_and_missing_days():
    rows = []
    for code in ("A", "B"):
        for day in pd.date_range("2025-01-01", "2025-01-31"):
            if code == "B" and day.day == 31:
                continue
            rows.append({
                "detention_facility_code": code,
                "date": day,
                "daily_pop": 10,
                "midnight_pop": 9,
            })
    rows.append({"detention_facility_code": "A", "date": "2025-01-01", "daily_pop": 10, "midnight_pop": 9})
    result = audit_population_coverage(pd.DataFrame(rows), ["A", "B"], "2025-01-01")
    assert result["duplicate_count"] == 1
    assert result["common_complete_months"] == []
    assert result["coverage"].set_index("detention_facility_code").loc["A", "complete_month"]
    assert not result["coverage"].set_index("detention_facility_code").loc["B", "complete_month"]


def test_population_audit_validates_input():
    with pytest.raises(ValueError, match="missing required columns"):
        audit_population_coverage(pd.DataFrame(), ["A"])
    with pytest.raises(ValueError, match="at least one code"):
        audit_population_coverage(pd.DataFrame(columns=["detention_facility_code", "date", "daily_pop", "midnight_pop"]), [])
