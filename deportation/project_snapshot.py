"""This project's snapshot adapter: the template's `SnapshotAdapter` plus what only this project knows.

The copied `snapshot_adapter.py` stays as the template has it. Differences from it live here:

* Each report names its Data and Methods Guide with the `guide_stem` its notebook passes to
  `session.write` (`Pax_Data_and_Methods_Guide`), not the registry's `<slug>-data-and-methods`.
  `GUIDE_STEMS` is that one list; a run is checked for, and a snapshot verified against, those names.
* The kernel can still be chosen with `$DEPORTATION_PAPERMILL_KERNEL` (the old command's name).

`main` is the `snapshot` command with this adapter in place of the template's.
"""
from __future__ import annotations

from . import input_sources, snapshot_cli
from .config import relative_path
from .run_manifest import read_manifest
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
    @property
    def kernel_env_var(self):
        return "DEPORTATION_PAPERMILL_KERNEL"

    @property
    def required_exports(self):
        return tuple(dict.fromkeys(name for report in self.reports for name in report_files(report)))

    def required_exports_for_run(self, label):
        return tuple(report_files(self.members[label][0]))

    def finalize_exports(self, label, exports):
        """Check the inputs the notebook read against `input_sources.csv` (before the seal, so a bad row stops the
        run), list that file itself among the inputs, then record where each came from in the sealed manifest."""
        partial = read_manifest(exports)
        recorded = (partial or {}).get("inputs")
        input_root = self.input_directory(self.members[label][0]).resolve()
        rows = input_sources.describe(input_root, recorded) if recorded else []
        if rows:
            input_sources.record_table_as_input(exports, input_root)
        super().finalize_exports(label, exports)
        if rows:
            input_sources.record(exports, rows)

    def export_report(self, executed, mirror):
        """As the template's, but the files asked for carry the project's guide names."""
        report = next(r for r in self.reports if f"{r.id}.ipynb" == executed.name)
        exports = self.exports_directory(mirror)
        absent = [name for name in report_files(report)
                  if not (exports / relative_path(name)).is_file() or not (exports / relative_path(name)).stat().st_size]
        if absent:
            raise RuntimeError(f"{report.id}: the notebook did not write the report ({', '.join(absent)} missing or empty). "
                               "End the notebook with session.write(report, OUTPUT_ROOT, guide_stem=...).")


def main(argv=None):
    """The `snapshot` command, run with `ProjectSnapshotAdapter`."""
    original = snapshot_cli.SnapshotAdapter
    snapshot_cli.SnapshotAdapter = ProjectSnapshotAdapter
    try:
        return snapshot_cli.main(argv)
    finally:
        snapshot_cli.SnapshotAdapter = original


if __name__ == "__main__":
    raise SystemExit(main())
