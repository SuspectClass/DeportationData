"""This project's snapshot adapter: the project's `SnapshotAdapter` plus what only its runs need.

* Each report names its Data and Methods Guide with the `guide_stem` its notebook passes to
  `session.write` (`Pax_Data_and_Methods_Guide`), not the registry's `<slug>-data-and-methods`.
  `GUIDE_STEMS` is that one list; a run is checked for, and a snapshot verified against, those names.
* The kernel can still be chosen with `$DEPORTATION_PAPERMILL_KERNEL` (the old command's name).

`commands.py` makes the `snapshot` command with this adapter.
"""
from __future__ import annotations

from .snapshot_adapter import SnapshotAdapter

# report id -> the guide's file name, without extension (the `guide_stem` of the notebook's `session.write`)
GUIDE_STEMS = {
    "analysis-1": "Pax_Data_and_Methods_Guide",
    "analysis-cafe": "Oakland_County_Data_and_Methods_Guide",
    "analysis-macomb": "Macomb_County_Data_and_Methods_Guide",
    "analysis-novi": "Novi_ICE_Detentions_Data_and_Methods_Guide",
    "analysis-willow-run": "Willow_Run_Pipeline_Data_and_Methods_Guide",
    "analysis-michigan-responses": "Michigan_ICE_Detainer_Responses_Data_and_Methods_Guide",
    "analysis-oakland-vs-washtenaw-responses": "ICE_Detainer_Responses_Oakland_vs_Washtenaw_Data_and_Methods_Guide",
}


def report_files(report) -> list[str]:
    """The files every run of `report` writes: its report, and its guide under the project's name."""
    files = [f"{report.slug}.md", f"{report.slug}.docx"]
    if report.guide_sections:
        stem = GUIDE_STEMS.get(report.id, f"{report.slug}-data-and-methods")
        files += [f"{stem}.md", f"{stem}.docx"]
    return files


class ProjectSnapshotAdapter(SnapshotAdapter):
    unwritten_report_hint = "End the notebook with session.write(report, OUTPUT_ROOT, guide_stem=...)."

    @property
    def kernel_env_var(self):
        return "DEPORTATION_PAPERMILL_KERNEL"

    def report_files_for(self, report):
        return report_files(report)
