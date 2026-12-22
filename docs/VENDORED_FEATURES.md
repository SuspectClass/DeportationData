# Vendored template features

Template: https://github.com/SuspectClass/ScottDataNotebookTemplate
Features are described in the template's
[docs/FEATURES.md](https://github.com/SuspectClass/ScottDataNotebookTemplate/blob/main/docs/FEATURES.md);
how to take or update one is in [TEMPLATE_FEATURES.md](TEMPLATE_FEATURES.md).

Features are recorded as they are taken. Some files began as older copies of
template code (see [TEMPLATE_ADOPTION.md](TEMPLATE_ADOPTION.md)); they are not recorded here
until they are replaced by a verbatim copy at a known template commit.

| Feature ID | Template commit | Updated | Local changes |
| --- | --- | --- | --- |
| registry | 2b60bbf413791487b421e2c86ce54b7eace69ef5 | 2026-12-21 | Code is appended to `deportation/config.py` (beside the data paths) instead of being a file of its own, with a provenance comment; `jupytext` is imported inside `notebook_parameters` so importing the data paths does not need it. `config/reports.toml` is project-owned (3 reports). The template's registry tests need its runner, so `tests/test_registry.py` is project-written. A report's `slug` may have upper-case letters (`safe_slug`, beside `safe_name`; ids stay lower case), because this project's report files are named `ANALYSIS-1.md`. |
| notebook-sync | 2b60bbf413791487b421e2c86ce54b7eace69ef5 | 2026-12-21 | `jupytext.toml` unchanged. The three tracked notebook sources had only their header normalized (kernel and language metadata dropped). Poe `sync` names this project's three notebooks; `materialize` comes with the runner. Because the sources carry no kernelspec any more, `baseline_runner.py` (this project's own older runner, to be replaced by feature 8) adds one when it writes the working notebook. |
| table-metadata | 2b60bbf413791487b421e2c86ce54b7eace69ef5 | 2026-12-21 | `table_metadata.py` unchanged. `tests/test_table_metadata.py`: two tests skipped (they need the display contract, feature 4, and the template's example notebook). Replaces the project's older copy; `locality_tables.py` is unchanged and still works with it. |
| agent-instructions | 2b60bbf413791487b421e2c86ce54b7eace69ef5 | 2026-12-21 | `AGENTS.md` is `AGENTS.project.md` with the project context filled in, a "Template adoption status" note (it describes the finished pattern; some commands do not exist here yet), and file references changed to this project's docs. `docs/IMPORTING.md` unchanged. |
| kernel | 2b60bbf413791487b421e2c86ce54b7eace69ef5 | 2026-12-21 | `kernel.py` unchanged; not used yet (the runner and snapshot adapter launch it). `tests/test_kernel.py` is project-written, because the template tests it inside its runner tests. |
| exporter (partial) | 2b60bbf413791487b421e2c86ce54b7eace69ef5 | 2026-12-21 | `data_methods_export.py` and its test only (replacing the project's older copies). Local change: the longer `finish_docx` docstring added in review of PR #1 (worth contributing back to the template). The guide's Pandoc call now uses `--from=markdown-implicit_figures` (the template's); none of the guides found in `exports/` contains an image, so nothing changes there. The rest of the exporter waits on decisions about file names and notebook changes. |
| manifest (partial) | 2b60bbf413791487b421e2c86ce54b7eace69ef5 | 2026-12-21 | `run_manifest.py`, `git_provenance.py`, `lockcheck.py`, `unredacted.py` only; `seal.py` and `input_files.py` come with the runner (feature 2). Headers added; the only other change is `notebook_project` -> `deportation` in the tests' imports. |
| publish (partial) | 2b60bbf413791487b421e2c86ce54b7eace69ef5 | 2026-12-21 | `labels.py` only (copied early because it has no dependencies); the rest of `publish` comes later. |
