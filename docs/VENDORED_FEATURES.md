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
| manifest (partial) | 2b60bbf413791487b421e2c86ce54b7eace69ef5 | 2026-12-21 | `run_manifest.py`, `git_provenance.py`, `lockcheck.py`, `unredacted.py` only; `seal.py` and `input_files.py` come with the runner (feature 2). Headers added; the only other change is `notebook_project` -> `deportation` in the tests' imports. |
| publish (partial) | 2b60bbf413791487b421e2c86ce54b7eace69ef5 | 2026-12-21 | `labels.py` only (copied early because it has no dependencies); the rest of `publish` comes later. |
