"""Generate the Michigan facility-to-agency file, ``data/geography/mi_detainer_agencies.csv``.

ICE's detainer records name facilities inconsistently. This assigns each Michigan facility code an agency,
an agency type and a county, by rules on the name and city plus the exceptions in
``data/geography/mi_detainer_agency_overrides.csv``. See ``docs/reference-data/mi-detainer-agencies.md``.

    poetry run poe generate-mi-detainer-agencies           # show how the current file would change
    poetry run poe generate-mi-detainer-agencies --write   # replace it
"""
from __future__ import annotations

import argparse
import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, fields
from enum import StrEnum
from pathlib import Path

import duckdb
import pandas as pd

from deportation.config import DATASET_FILES, REFERENCE_FILES

OVERRIDES_PATH = Path(REFERENCE_FILES["michigan_detainer_agencies"]).with_name("mi_detainer_agency_overrides.csv")


class AgencyType(StrEnum):
    COUNTY_JAIL_SHERIFF = "county_jail_sheriff"
    MUNICIPAL_POLICE = "municipal_police"
    STATE_POLICE = "state_police"
    STATE_CORRECTIONS = "state_corrections"
    FEDERAL_OR_CONTRACT = "federal_or_contract"
    UNRESOLVED = "unresolved"


# The reports compare local and state law enforcement, which decide for themselves whether to honor a
# detainer. Prisons, federal facilities and unresolved codes are left out.
COMPARED_TYPES = frozenset({AgencyType.COUNTY_JAIL_SHERIFF, AgencyType.MUNICIPAL_POLICE, AgencyType.STATE_POLICE})

# The patterns below are matched against ICE's facility name in capitals. Unless a link is given, they
# come from reading the names in ICE's Michigan detainer records, and have no outside source.

FEDERAL_NAME = re.compile("|".join([
    r"US MARSHAL", r"\bU\.?S\.? ",  # federal by name
    r"FED\.",                       # "MILAN FED.CORR.INST.": https://www.bop.gov/locations/institutions/mil/
    r"DETENTION CENTER",            # assumes a "detention center" is a federal or contract facility
    r"LIRS",                        # Lutheran Immigration and Refugee Service, now Global Refuge:
                                    # https://en.wikipedia.org/wiki/Global_Refuge
    r"BCS ",                        # taken to be Bethany Christian Services, a contractor (not confirmed)
    r"SAMARITAN", r"CASA DEL SOL",  # contractors' programs, not jails
    r"HOLDROOM",                    # taken to be ICE's own hold rooms, not police lockups (not confirmed)
]))
# ICE's facility codes for Federal Bureau of Prisons sites begin with this.
BUREAU_OF_PRISONS_CODE_PREFIX = "BOP"

STATE_PRISON_NAME = re.compile("|".join([
    r"CORR", r"C\.F\.", r"COR\b",   # "Correctional Facility" and its abbreviations
    # Prisons whose ICE names may not say so: https://en.wikipedia.org/wiki/List_of_Michigan_state_prisons
    r"COTTON", r"KINROSS", r"THUMB REGIONAL", r"HANDLON",
]))
# County jails whose names would otherwise match STATE_PRISON_NAME.
COUNTY_CORRECTIONS_NAME = re.compile(r"MONROE COUNTY|MACOMB CO\.")

STATE_POLICE_NAME = re.compile(r"MICH ST POL")

MUNICIPAL_POLICE_NAME = re.compile("|".join([
    r"POLICE", r"\bPD\b", r"POL DEPT",
    r"TRENTON CITY JAIL",  # a city's jail, run by its police, not a county's
]))

# The county in a county jail's name: the text before "CO", "CO.", "CO," or "COUNTY". ICE puts its own
# facility code, CALHOMI, in front of Calhoun County's name.
COUNTY_IN_NAME = re.compile(r"(?:CALHOMI )?([A-Z\. ']+?)\s*(?:CO\b|COUNTY|CO\.|CO,)")
# ICE's abbreviations for Grand Traverse and Gratiot counties, as in "GRAND TRAVERSE CO.,G.T.MI".
COUNTY_ABBREVIATIONS = {"GRATR": "GRANDTRAVERSE", "GRATI": "GRATIOT"}

MICHIGAN = "MI"
MICHIGAN_IN_DETAINERS = "MICHIGAN"  # ICE's detainer records spell the state out
# Michigan's state FIPS code, the first two digits of its county codes:
# https://www.census.gov/library/reference/code-lists/ansi.html
MICHIGAN_STATE_FIPS = "26"
COUNTY_FIPS_DIGITS = 3  # a county code without its state's two digits

NO_COUNTY = "none"  # in the overrides file: leave the county blank


@dataclass(frozen=True)
class Facility:
    """A facility code as ICE's detainer records describe it."""

    code: str
    name: str
    city: str
    requests: int


@dataclass(frozen=True)
class Override:
    """Values that replace what the rules give one facility; ``None`` or blank keeps the rule's value."""

    agency_name: str
    agency_type: AgencyType | None
    county: str


@dataclass(frozen=True)
class Overrides:
    facilities: Mapping[str, Override]  # by facility code
    city_counties: Mapping[str, str]    # city key (see ``key``) -> county key


@dataclass(frozen=True)
class Agency:
    """One row of the generated file; the field names are its columns."""

    facility_code: str
    facility_name: str
    facility_city: str
    agency_name: str
    agency_type: str
    county_fips: str
    county_name: str
    include_in_comparison: str


COLUMNS = [field.name for field in fields(Agency)]


def key(text: str) -> str:
    """A name reduced to its capital letters, so spacing and punctuation don't matter."""
    return re.sub(r"[^A-Z]", "", text.upper())


def agency_type(name: str, code: str) -> AgencyType:
    """The kind of agency a facility belongs to, from its name; a county jail when nothing else matches."""
    upper = name.upper()
    if FEDERAL_NAME.search(upper) or code.startswith(BUREAU_OF_PRISONS_CODE_PREFIX):
        return AgencyType.FEDERAL_OR_CONTRACT
    if STATE_PRISON_NAME.search(upper) and not COUNTY_CORRECTIONS_NAME.search(upper):
        return AgencyType.STATE_CORRECTIONS
    if STATE_POLICE_NAME.search(upper):
        return AgencyType.STATE_POLICE
    if MUNICIPAL_POLICE_NAME.search(upper):
        return AgencyType.MUNICIPAL_POLICE
    return AgencyType.COUNTY_JAIL_SHERIFF


def county_names_by_fips(gazetteer: pd.DataFrame) -> dict[str, str]:
    """From the Census county gazetteer."""
    return dict(zip(gazetteer["GEOID"], gazetteer["NAME"]))


def place_counties(crosswalk: pd.DataFrame) -> dict[str, str]:
    """Michigan place key -> county FIPS, from the MCDC place-to-county crosswalk."""
    places = crosswalk[crosswalk["State abbreviation"] == MICHIGAN].copy()
    places["population"] = places["Total population (2020 Census)"].astype(float)
    places["key"] = (places["Place name"]
                     .str.replace(rf",\s*{MICHIGAN}$", "", regex=True)
                     .str.replace(r"\s+(city|village|town|CDP|charter township|township)$", "", regex=True, case=False)
                     .map(key))
    # A place in several counties goes to the county holding most of its people.
    places = places.sort_values("population", ascending=False).drop_duplicates("key")
    return {
        place: MICHIGAN_STATE_FIPS + fips.zfill(COUNTY_FIPS_DIGITS) if len(fips) <= COUNTY_FIPS_DIGITS else fips
        for place, fips in zip(places["key"], places["County FIPS code"].astype(str))
    }


def build(facilities: Iterable[Facility], county_names: Mapping[str, str], places: Mapping[str, str],
          overrides: Overrides) -> pd.DataFrame:
    """One ``Agency`` row per facility, most requests first."""
    county_fips = {key(re.sub(r" County$", "", name)): fips for fips, name in county_names.items()}

    agencies = []
    for facility in sorted(facilities, key=lambda f: f.requests, reverse=True):
        override = overrides.facilities.get(facility.code)
        kind = (override and override.agency_type) or agency_type(facility.name, facility.code)

        fips = None
        if kind == AgencyType.COUNTY_JAIL_SHERIFF:
            match = COUNTY_IN_NAME.match(facility.name.upper())
            county_key = key(match.group(1)) if match else ""
            fips = county_fips.get(COUNTY_ABBREVIATIONS.get(county_key, county_key))
        if fips is None:
            city = key(facility.city)
            city = overrides.city_counties.get(city, city)
            fips = county_fips.get(city) or places.get(city)
        if override and override.county:
            fips = None if override.county == NO_COUNTY else county_fips[key(override.county)]
        county = county_names.get(fips, "") if fips else ""

        name = override.agency_name if override else ""
        if not name:
            name = county if kind == AgencyType.COUNTY_JAIL_SHERIFF and county else facility.name.title()

        agencies.append(Agency(
            facility_code=facility.code, facility_name=facility.name, facility_city=facility.city,
            agency_name=name, agency_type=str(kind), county_fips=fips or "", county_name=county,
            include_in_comparison=str(kind in COMPARED_TYPES)))
    return pd.DataFrame([asdict(agency) for agency in agencies], columns=COLUMNS)


def merge_with_current_file(built: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    """Lay the new rows out as the current file is: same order, new codes at the end.

    A code that has left ICE's data keeps its current row.
    """
    new_rows = built.set_index("facility_code", drop=False)
    old_rows = current.set_index("facility_code", drop=False)
    in_old_order = [new_rows.loc[[code]] if code in new_rows.index else old_rows.loc[[code]]
                    for code in old_rows.index]
    added = new_rows[~new_rows.index.isin(old_rows.index)]
    return pd.concat(in_old_order + [added], ignore_index=True)[COLUMNS]


def differences(built: pd.DataFrame, current: pd.DataFrame) -> list[str]:
    """What generating would change, one line per new code or changed value."""
    old = current.set_index("facility_code")
    lines = []
    for row in built.to_dict("records"):
        code = row["facility_code"]
        if code not in old.index:
            lines.append(f"new code, check it: {code} ({row['facility_name']}): {row['agency_name']}, "
                         f"{row['agency_type']}, {row['county_name'] or 'no county'}")
            continue
        for column in COLUMNS[1:]:
            if row[column] != old.at[code, column]:
                lines.append(f"{code} {column}: {old.at[code, column]!r} -> {row[column]!r}")
    return lines


def _read_text_csv(path: str | Path, **options) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False, **options)


def load_overrides(path: str | Path = OVERRIDES_PATH) -> Overrides:
    """The exceptions file, refusing a row without a reason, a key listed twice or an unknown kind."""
    facilities: dict[str, Override] = {}
    city_counties: dict[str, str] = {}
    for row in _read_text_csv(path).to_dict("records"):
        name, key_type = row["key"], row["key_type"]
        listed = name in (city_counties if key_type == "city" else facilities)
        if key_type not in ("facility", "city") or not row["reason"].strip() or listed:
            raise ValueError(f"{path}: {name} has an unknown key_type, no reason, or is listed twice")
        if key_type == "city":
            city_counties[name] = key(row["county"])
        else:
            kind = AgencyType(row["agency_type"]) if row["agency_type"] else None
            facilities[name] = Override(row["agency_name"], kind, row["county"])
    return Overrides(facilities, city_counties)


def load_facilities() -> list[Facility]:
    rows = duckdb.execute(
        """SELECT detention_facility_code, any_value(detention_facility), any_value(facility_city), count(*)
           FROM read_parquet(?)
           WHERE facility_state = ? AND NOT coalesce(duplicate_drop_row, false)
           GROUP BY 1 ORDER BY 1""", [DATASET_FILES["detainers"], MICHIGAN_IN_DETAINERS]).fetchall()
    return [Facility(*row) for row in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the Michigan detainer agency file.")
    parser.add_argument("--write", action="store_true", help="replace the current file")
    write = parser.parse_args().write

    gazetteer = _read_text_csv(REFERENCE_FILES["michigan_county_gazetteer"], sep="|")
    gazetteer.columns = gazetteer.columns.str.strip()
    crosswalk = _read_text_csv(REFERENCE_FILES["mcdc_place_county_crosswalk"], encoding="latin-1")
    built = build(load_facilities(), county_names_by_fips(gazetteer), place_counties(crosswalk), load_overrides())

    path = Path(REFERENCE_FILES["michigan_detainer_agencies"])
    if path.exists():
        current = _read_text_csv(path)
        built = merge_with_current_file(built, current)
        print("\n".join(differences(built, current)) or "No differences from the current file.")
    if write:
        built.to_csv(path, index=False)
        print(f"Wrote {path}. Update its sha256 in data/input_sources.csv.")


if __name__ == "__main__":
    main()
