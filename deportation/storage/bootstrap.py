# Copied from ScottDataNotebookTemplate on 2026-12-29, unchanged apart from this header and the repository name (SuspectClass/DeportationData).
# https://github.com/SuspectClass/ScottDataNotebookTemplate/blob/e75cb00/src/notebook_project/storage/bootstrap.py
"""The one line that reproduces a publication from nothing.

The script is `scripts/bootstrap.sh` in this repository, served by GitHub at a tag or commit, so the address says where
it came from. It is given that same ref (to fetch `scripts/bootstrap.py` at) and where the publication is.
"""

from __future__ import annotations

REPOSITORY = "SuspectClass/DeportationData"  # a project made from the template changes this to its own, and in scripts/bootstrap.sh
RAW = f"https://raw.githubusercontent.com/{REPOSITORY}"


def script_url(ref: str) -> str:
    return f"{RAW}/{ref}/scripts/bootstrap.sh"


def command(ref: str, reference: str) -> str:
    """The line for the publication `reference` names (see `Storage.reference`), with the code at `ref`."""
    return f"curl -fsSL '{script_url(ref)}' | sh -s -- {ref} '{reference}'"
