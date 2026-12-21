"""DeportationData-specific settings and project operations for notebook baselines."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

from .baseline_runner import BaselineRunner


class DeportationBaselineAdapter(BaselineRunner):
    """Configure the shared baseline workflow for the DeportationData notebook."""

    @property
    def code_dir(self) -> Path:
        return Path(__file__).resolve().parents[1]

    @property
    def base_dir(self) -> Path:
        return self.code_dir.parent

    @property
    def notebook_source(self) -> Path:
        return self.code_dir / "pax_report.py"

    @property
    def notebook_name(self) -> str:
        return "pax_report.ipynb"

    @property
    def notebook_sources(self) -> tuple[tuple[Path, str], ...]:
        return (
            (self.code_dir / "pax_report.py", "pax_report.ipynb"),
            (self.code_dir / "oakland_cafe_report.py", "oakland_cafe_report.ipynb"),
            (self.code_dir / "macomb_county_report.py", "macomb_county_report.ipynb"),
            (self.code_dir / "willow_run_pipeline_report.py", "willow_run_pipeline_report.ipynb"),
        )

    @property
    def data_dir(self) -> Path:
        return self.base_dir / "data"

    @property
    def baseline_root(self) -> Path:
        return self.code_dir / ".notebook-baselines"

    @property
    def source_inputs(self) -> list[Path]:
        from .config import DATASET_FILES, REFERENCE_FILES

        return [Path(path) for path in {**DATASET_FILES, **REFERENCE_FILES}.values()]

    @property
    def copy_ignore(self):
        return shutil.ignore_patterns(
            ".git", ".venv", "__pycache__", ".pytest_cache", "tmp",
            ".notebook-baselines", "*.ipynb", "*.pyc",
        )

    @property
    def run_modes(self) -> dict:
        return {"analysis": {"parameters": {}}}

    @property
    def required_exports(self) -> tuple[str, ...]:
        return (
            "analysis-1/ANALYSIS-1.md",
            "analysis-1/ANALYSIS-1.docx",
            "analysis-cafe/ANALYSIS-CAFE.md",
            "analysis-cafe/ANALYSIS-CAFE.docx",
            "analysis-macomb/ANALYSIS-MACOMB.md",
            "analysis-macomb/ANALYSIS-MACOMB.docx",
            "analysis-macomb/macomb_detainer_requests.tsv",
            "analysis-macomb/macomb_arrests.tsv",
            "analysis-macomb/macomb_detention_stints.tsv",
            "analysis-macomb/macomb_arrest_detainer_matches.tsv",
            "analysis-willow-run/ANALYSIS-WILLOW-RUN.md",
            "analysis-willow-run/ANALYSIS-WILLOW-RUN.docx",
            "analysis-willow-run/Willow_Run_Pipeline_Data_and_Methods_Guide.md",
            "analysis-willow-run/Willow_Run_Pipeline_Data_and_Methods_Guide.docx",
            "analysis-willow-run/willow_run_origin_facilities.tsv",
            "oakland_arrest_journeys.tsv",
            "four_county_jail_admissions.tsv",
            "facility_daily_population.tsv",
            "oakland_detainers.tsv",
            "EXPORTS.docx",
        )

    @property
    def diff_assets_dir(self) -> Path:
        return self.code_dir / "scripts"

    @property
    def self_test_report(self) -> Path:
        return Path("analysis/exports/analysis-1/ANALYSIS-1.md")

    @property
    def kernel_env_var(self) -> str:
        return "DEPORTATION_PAPERMILL_KERNEL"

    @property
    def default_kernel_name(self) -> str:
        return "python3"

    def make_mirror(self, root: Path) -> Path:
        """Copy code into a disposable tree and link the large source inputs."""
        root.mkdir(parents=True, exist_ok=True)
        mirror = root / "project"
        shutil.copytree(self.code_dir, mirror / "code", ignore=self.copy_ignore)

        # config.py resolves all input paths relative to the mirrored project
        # root. Symlinks keep the mirror small while notebook outputs stay local.
        for relative, source in (
            (Path("parquet"), self.base_dir / "parquet"),
            (Path("data"), self.base_dir / "data"),
            (Path("County Jails"), self.base_dir / "County Jails"),
        ):
            if source.exists():
                (mirror / relative).symlink_to(source.resolve(), target_is_directory=True)

        self.exports_directory(mirror).mkdir(parents=True)
        return mirror

    def exports_directory(self, mirror: Path) -> Path:
        return mirror / "exports"

    def export_report(self, executed: Path, mirror: Path) -> None:
        """Re-render Macomb and Willow Run from their executed cells after Papermill finishes."""
        if executed.name == "willow_run_pipeline_report.ipynb":
            from .novi_report_export import write_novi_report
            from .willow_run_report import EXPORTS_SUBDIR, FIGURE_ALT, REPORT_STEM

            write_novi_report(executed, self.exports_directory(mirror) / EXPORTS_SUBDIR,
                              report_stem=REPORT_STEM, figure_alt=FIGURE_ALT)
            return
        if executed.name != "macomb_county_report.ipynb":
            return
        from .macomb_report_export import write_macomb_report

        write_macomb_report(executed, self.exports_directory(mirror) / "analysis-macomb")

    def linked_report_images(self, run: Path) -> set[str]:
        """Keep all generated PNGs in comparisons, including report figures."""
        return {
            str(path.relative_to(run))
            for path in (run / "exports").rglob("*.png")
            if path.is_file()
        }

    def ignore_png_copy(self, relative: str, linked_images: set[str]) -> bool:
        return False

    def verification_summary(self, parameters: dict) -> dict:
        return {"parameters": parameters}

    def _default_current(self) -> Path:
        """Use the accepted link when present, otherwise start from Phase 0."""
        root = self.baseline_root
        for name in (".current", "current", "pre-refactor-1"):
            candidate = root / name
            if candidate.exists() or candidate.is_symlink():
                return candidate
        return root / "pre-refactor-1"

    def _cli(self) -> None:
        """Report missing or malformed capture inputs without a Python traceback."""
        try:
            super()._cli()
        except (OSError, json.JSONDecodeError, KeyError) as error:
            print(f"Notebook baseline error: {error}", file=sys.stderr)
            raise SystemExit(2) from None

    def _normalize_legacy_capture(self, source: Path, destination: Path) -> Path:
        """Adapt earlier single-run captures in a temporary tree for shared review."""
        manifest_path = source / "manifest.json"
        if not source.is_dir():
            raise FileNotFoundError(
                f"Baseline capture directory not found: {source}. "
                "Pass an existing capture path or create the Phase 0 baseline first."
            )
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Baseline capture has no manifest: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if "runs" in manifest:
            return source

        artifacts = source / "artifacts"
        run = destination / "analysis"
        exports = run / "exports"
        exports.mkdir(parents=True)
        for relative, details in manifest["artifacts"].items():
            artifact = artifacts / relative
            if not artifact.is_file():
                raise FileNotFoundError(f"Legacy capture artifact is missing: {artifact}")
            if artifact.stat().st_size != details["size_bytes"] or self.sha256(artifact) != details["sha256"]:
                raise RuntimeError(f"Legacy capture artifact changed since capture: {artifact}")
            target = exports / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(artifact, target)

        executed = source / "executed.ipynb"
        shutil.copy2(executed, run / "executed.ipynb")
        notebook = json.loads(executed.read_text(encoding="utf-8"))
        kernel_name = notebook.get("metadata", {}).get("kernelspec", {}).get("name", self.default_kernel_name)
        from .config import DATASET_FILES, REFERENCE_FILES

        legacy_inputs = manifest["inputs"]
        inputs = {
            Path(path).relative_to(self.base_dir).as_posix(): legacy_inputs[name]["sha256"]
            for name, path in {**DATASET_FILES, **REFERENCE_FILES}.items()
        }
        normalized = {
            "python": manifest["python"],
            "papermill": manifest["dependencies"]["papermill"],
            "kernel_name": kernel_name,
            "inputs": inputs,
            "runs": {"analysis": {"executed_notebook": "executed.ipynb", "exports_directory": "exports"}},
        }
        (destination / "manifest.json").write_text(json.dumps(normalized, indent=2) + "\n", encoding="utf-8")
        return destination

    def compare(self, baseline: Path, candidate: Path) -> dict:
        """Compare new captures and retain support for the earlier capture layout."""
        baseline, candidate = baseline.expanduser().resolve(), candidate.expanduser().resolve()
        with tempfile.TemporaryDirectory(prefix="notebook-baseline-compat-") as temporary:
            root = Path(temporary)
            left = self._normalize_legacy_capture(baseline, root / "baseline")
            right = self._normalize_legacy_capture(candidate, root / "candidate")
            return super().compare(left, right)

    def verify(self, destination: Path) -> dict:
        destination = destination.expanduser().resolve()
        with tempfile.TemporaryDirectory(prefix="notebook-baseline-compat-") as temporary:
            normalized = self._normalize_legacy_capture(destination, Path(temporary) / "capture")
            return super().verify(normalized)

    def self_test(self, baseline: Path) -> dict:
        baseline = baseline.expanduser().resolve()
        with tempfile.TemporaryDirectory(prefix="notebook-baseline-compat-") as temporary:
            normalized = self._normalize_legacy_capture(baseline, Path(temporary) / "capture")
            return super().self_test(normalized)

    def html_report(self, baseline: Path, candidate: Path, output: Path) -> dict:
        baseline, candidate = baseline.expanduser().resolve(), candidate.expanduser().resolve()
        output = output.expanduser().resolve()
        with tempfile.TemporaryDirectory(prefix="notebook-baseline-compat-") as temporary:
            root = Path(temporary)
            left = self._normalize_legacy_capture(baseline, root / "baseline")
            right = self._normalize_legacy_capture(candidate, root / "candidate")
            return super().html_report(left, right, output)
