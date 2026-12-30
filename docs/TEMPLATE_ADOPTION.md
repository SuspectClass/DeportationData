# Template adoption: features and current status

Compared against
[ScottDataNotebookTemplate](https://github.com/SuspectClass/ScottDataNotebookTemplate) at
commit `2b60bbf413791487b421e2c86ce54b7eace69ef5` (2026-12-21). Feature IDs and numbers are the
template's ([docs/FEATURES.md](https://github.com/SuspectClass/ScottDataNotebookTemplate/blob/2b60bbf413791487b421e2c86ce54b7eace69ef5/docs/FEATURES.md)).
How to take a feature is in [TEMPLATE_FEATURES.md](TEMPLATE_FEATURES.md); what has been taken is
in [VENDORED_FEATURES.md](VENDORED_FEATURES.md).

Status key: **none** = nothing comparable here; **own** = this project has its own different
implementation; **fork** = began as an older copy of the template's file and has diverged;
**partial** = some of the feature's behavior exists.

## Comparison

| # | ID | Status | What this project has now | What adopting it changes |
| --- | --- | --- | --- | --- |
| 1 | `registry` | taken (see VENDORED_FEATURES) | Reports are hard-coded in `deportation/baseline_adapter.py` (`notebook_sources`, `required_exports`). `deportation/config.py` is something else: dataset and reference-file paths under the parent directory, and codebook labels. | `config/reports.toml` becomes the one list of reports. The template's `config.py` cannot replace ours; its registry code needs to live beside the data-path config (new module or a rename), and the reports in `required_exports` move into TOML. |
| 2 | `runner` | partial: `runner.py`, `cli.py`, `compare.py` and `reproduce.py` copied into `deportation/` and run through `project_cli.py` with the project's adapter (`poe execute`, `clean-exports`, `reproduce`, `checkout-run`, `compare-exports`); `scripts/bootstrap.{sh,py}` copied, unwired | `poe snapshot` captures all reports; `poe execute --report <id>` runs one into its sealed folder `exports/<id>/` (one local change to the runner's containment check). Not wired: `materialize`, `versions`, `smoke`, `hygiene`. | Adds the rest: `materialize`, `versions`. Depends on 1, 3, 7, 8 and 15. |
| 3 | `kernel` | taken, not used yet (see VENDORED_FEATURES) | No network guard (no loopback-only kernel). | Copy `kernel.py`; needed by 2 and 8. Check that no report fetches over the network first. |
| 4 | `display` | taken (see VENDORED_FEATURES); used by all three notebooks | Reports mark internal cells with `report_internal` tags, and `report_export.py` filters on tags. No MIME-marked outputs. | Notebooks mark report content with `markdown`, `ReportDisplay`, `emit`; unmarked output is not exported. **Large**: every notebook changes. |
| 5 | `figures` | taken (see VENDORED_FEATURES); used by all three notebooks (`report_figures.py` keeps only the Sankey helpers) | `deportation/report_figures.py` holds Sankey helpers (adapted from FlockData). Figures are not named or numbered by a manager and have no required alt text. | Add `figures.py` for name, number and alt text; keep `report_figures.py` for the Sankey drawing. Needs 4 and 15. |
| 6 | `templates` | taken (see VENDORED_FEATURES); `report_templates.py` and `deferred_markdown.py` are the template's | `deportation/report_templates.py` (97 lines) is an older copy; deferred Markdown is inside `report_export.py` as a `flock` MIME type. No `data-guide:` cells. | Replace with `report_templates.py` and `deferred_markdown.py`; retag notebook cells. |
| 7 | `exporter` | taken (see VENDORED_FEATURES); copied, behind `report_adapter.py`; all three reports use them | `report_export.py` (205 lines) and `data_methods_export.py` (89 lines, close to the template's older version) plus per-report `macomb_report_export.py` and `novi_report_export.py`. | Replace with the template's exporter; per-report export modules mostly go away. Needs 1, 4, 6, 15. Pandoc already required. |
| 8 | `baselines` | taken (see VENDORED_FEATURES), partial; the template's modules, tests and assets are copied into `deportation/`; all three notebooks are switched to the runner contract (the snapshot tool captures them with `--report analysis-macomb` / `analysis-cafe` / `analysis-1`, the old command could not run them); commands switched to `poe snapshot`, the old fork is deleted) | The template's runner, `poe snapshot`, captures in `.snapshots/`, diff2html assets in `deportation/assets/`. `check` is static checks plus unit tests; `check-full` adds `snapshot repeat`. The old fork is gone. | Done: command is `snapshot`, captures in `.snapshots/`, assets in `deportation/assets/`. **Old captures are not migrated**: the owner recaptures and accepts by hand. Needs 1, 3, 7, 15. |
| 9 | `notebook-sync` | taken (see VENDORED_FEATURES) | Jupytext percent `.py` sources are tracked. No `jupytext.toml`; `.gitignore` lists five `.ipynb` names, so five other notebooks show as untracked. No `materialize`/`sync`/`notebook` tasks. | Add `jupytext.toml`, ignore `*.ipynb`, add the three poe tasks. Small and independent. |
| 10 | `checks` | partial | `.pre-commit-config.yaml` (static check on commit, `check` on push); poe `lint`, `typecheck`, `check-static`, `check`; Ruff rules `F` only; MyPy lists three notebook files by name (`novi_report.py` and others missing). No `hygiene`, no `smoke`, no GitHub Actions workflow. | Add `.github/workflows/check.yml`, `smoke` and `hygiene`. `smoke` needs a synthetic dataset the project does not have. |
| 11 | `setup` | n/a | Not applicable to an existing project: `setup_project.py` configures a fresh clone. | Skip. (Its `docs/VENDORED_FEATURES.md` is created here by hand.) |
| 12 | `agent-instructions` | taken (see VENDORED_FEATURES) | No `AGENTS.md`. | Merge in sections from the template's `AGENTS.project.md` (reproducibility, notebook authorship, report/export boundary). Also `docs/IMPORTING.md`. Documentation only; no behavior change. |
| 13 | `table-metadata` | taken (see VENDORED_FEATURES) | `deportation/table_metadata.py` is an older copy (no `unit`, no `artifact`, no `guide_markdown`). Used by `locality_tables.py` and `tests/test_table.py`. | Replace with the template's file; small API additions only. Easy. |
| 14 | `project-readme` | own | A 27 KB `README.md` with this project's own structure. | Take sections for the features adopted; keep the project overview. |
| 15 | `manifest` | partial; modules copied (`run_manifest`, `git_provenance`, `lockcheck`, `unredacted`, `seal`, `input_files`); all three notebooks read their inputs through `InputFiles` and are sealed by the snapshot tool | `legacy_baseline_runner.py` records git identity, input and output hashes in each *capture's* `manifest.json`. Report export folders (`exports/`) carry no manifest and no `complete`/`mixed`/`failed` status. | Adds `run_manifest.py`, `git_provenance.py`, `lockcheck.py`, `seal.py`, `unredacted.py`, `input_files.py`. Reports declare their input files with `input_files`. |
| 16 | `publish` | partial: publication storage comes from `civic_notebook_tools.storage`, with Google Drive copied into `deportation/storage/`; `poe publications`, `data`, `gdrive-login` and `gdrive-token` are wired (no location configured, Google packages not installed yet) | Nothing on `main`. The `publication` branch (worktree `code-publication`) has an early `deportation/publication.py` (281 lines), tests, and `plans/DRIVE_PUBLICATION_AND_REPRODUCTION_PLAN.md` (phases 1-3 done, 4-7 open). Past test publishes are in `../publications/`. | See "Porting `publish`" below. |

## Suggested order

1. **Small and independent:** 9 `notebook-sync`, 13 `table-metadata`, 12 `agent-instructions`, 10 CI and hygiene.
2. **Foundations for publishing:** 1 `registry`, 15 `manifest`.
3. **`publish` (16)**, in the two slices below.
4. **Larger rewrites:** 3 `kernel`, 8 `baselines`, 2 `runner`, then 4, 5, 6, 7 (display, figures, templates, exporter) together, because they change every notebook.

## Porting `publish` (16)

What it is: `poe publications push|pull|list|verify|rollback|reserve` (publish a sealed run to a
folder or Google Drive with version history, fetch it back checked against `publication.json`),
`poe data push|pull` (the input files a run read), `poe reproduce`, `poe checkout-run`,
`poe compare-exports`, and `scripts/bootstrap.{sh,py}` (reproduce a run from nothing). Sign-in
uses each person's own Google OAuth "Desktop app" client; tokens live outside the repository.
Google libraries are an optional `storage` Poetry group.

What it needs, from the module imports (`grep "^from \."` over the template's `storage/`):

| Slice | Commands | Needs from other features |
| --- | --- | --- |
| A. Publish and fetch | `publications`, `gdrive-login`, `gdrive-token` | `config.py` registry functions (`load_reports`, `output_directory`, `location_base`, `shared_root`), `run_manifest.py`, `seal.py` (`compare_folder`), `lockcheck.py`, `unredacted.py`, `labels.py`. Requires each report's output folder to hold a `complete` `manifest.json`. |
| B. Data, reproduce, compare | `data`, `reproduce`, `checkout-run`, `compare-exports`, `bootstrap` | A, plus `runner.py`, `snapshot_adapter.py`, `baseline_runner.py` (the template's snapshot engine), `kernel.py`, `git_provenance.py`. This means features 2, 3 and 8 first. |

So **publishing cannot be taken alone**. The smallest working slice is features 1 + 15 + slice A,
with `seal.py` called from our existing adapter after a report's export so that each export
folder gets sealed. Slice B waits for the baselines rewrite.

Decisions this needs from the owner before work starts (per the template's rule that command,
config-key and output-layout changes are approved first):

1. **The registry:** where it goes, since `deportation/config.py` already means something else.
2. **Output layout:** published runs are `exports/<report id>/` folders with a manifest; we
   currently export to several differently named folders (`exports/analysis-1`, `analysis-cafe`,
   `analysis-willow-run`, ...) plus loose files in `exports/`.
3. **The `publication` branch:** what to keep. The template's feature replaces
   `deportation/publication.py`; its existing Drive folders and `publication.json` files would
   need a decision (keep, republish, or abandon).
4. **Python versions:** the template allows `>=3.11`; this project is `>=3.11,<3.15`. No conflict
   expected.
