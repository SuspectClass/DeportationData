# Taking features from the data notebook template

This project follows the patterns of
[ScottDataNotebookTemplate](https://github.com/SuspectClass/ScottDataNotebookTemplate).
The template is a collection of features that projects take à la carte and can update
later. This file is how to take or update one. The template's own
[docs/FEATURES.md](https://github.com/SuspectClass/ScottDataNotebookTemplate/blob/main/docs/FEATURES.md)
lists every feature with its files, dependencies, tests, config and packages; read that
section before copying anything.

What this project has taken so far is in [VENDORED_FEATURES.md](VENDORED_FEATURES.md). How
the project compares with each feature today, and the order to adopt them in, is in
[TEMPLATE_ADOPTION.md](TEMPLATE_ADOPTION.md).

Features are copied, not installed. There is no shared package, and no project depends on
the template at runtime.

## Package layout in this project

The template keeps package code in `src/notebook_project/` (called `pkg/` in its feature
sections). This project's package is `deportation/` at the repository root, so a template
path `src/notebook_project/x.py` is `deportation/x.py` here, and `from notebook_project...`
imports become `from deportation...`. Take the rename into account in step 2 below: compare
a template file with `git diff` by naming both paths, for example
`git diff HEAD:deportation/x.py template/main:src/notebook_project/x.py`.

## Updating a feature in this project

1. Add the template as a remote and fetch it:
   ```bash
   git remote add template https://github.com/SuspectClass/ScottDataNotebookTemplate.git   # once
   git fetch template
   ```
2. See what changed since your last copy. Use the file list from the feature's section in
   the template's FEATURES.md:
   ```bash
   git log --oneline template/main -- <files from the section>
   git diff HEAD template/main -- <files from the section>
   ```
3. Copy the files marked **copy as is** over your versions. Merge the files marked
   **project-owned** by hand: the diff shows what changed in the template, and your
   project's own settings stay.
4. Add the **tests**, **config**, **dependencies** and **ignore rules** the section lists.
5. Run `poetry run poe check`. Then follow the feature's own verification step.
6. Update the feature's row in `docs/VENDORED_FEATURES.md` with the template commit you
   copied from and today's date, so the next update knows its starting point.

Rules for copied files:

- Commit the verbatim copy by itself. In the next commit, add a header to each copied file
  (a docstring or comment at the top) saying it was copied unchanged apart from that header,
  with the date and a GitHub link to the file at the template commit you copied
  (`https://github.com/SuspectClass/ScottDataNotebookTemplate/blob/<commit>/<path>`). The
  author sees it when opening the file, and it shows up as one known block in each later
  diff against the template.
- A **copy as is** file is kept recognizable: prefer configuration, a subclass or the
  project-owned file to editing it. If you edit it for this project, add the change under
  "Local changes" in `docs/VENDORED_FEATURES.md`; if the change is general, contribute it
  back to the template (a should, not a must).
- If a feature depends on another feature, bring that one too. Dependencies are listed per
  feature, and the module graph is at the end of the template's FEATURES.md.

## When asked to "update the X feature"

1. Find X in the template's feature list and read its section for the file list,
   dependencies, tests, config and ignore rules. Read the row for X in
   `docs/VENDORED_FEATURES.md`. If there is none, create it (see below).
2. `git fetch template`, then see what changed since the recorded commit:
   `git log --oneline <recorded>..template/main -- <files>` and
   `git diff <recorded> template/main -- <files>`. Read the template's changed docs,
   especially the section for X, for interface changes.
3. Check the project's local changes against the template diff before copying. Replace
   **copy as is** files; merge **project-owned** files by hand; carry local changes forward
   or move them to a subclass or configuration.
4. If a dependency feature changed in a way X needs, update it too and record it. Do not
   update unrelated features in the same change.
5. If the diff changes a command, flag, config key or output layout, tell the owner and wait
   for approval before applying it (the template's
   [IMPORTING.md](https://github.com/SuspectClass/ScottDataNotebookTemplate/blob/main/docs/IMPORTING.md)).
6. Add or update the tests, config, ignore rules, scripts and packages the section lists.
   Run `poetry run poe check`, then the feature's own verification step.
7. Update the row (commit, date, local changes), and commit as
   "Update X feature from template <short hash>". Report what changed, what was merged by
   hand, and what was not tested.

## Tracking what the project has vendored

`docs/VENDORED_FEATURES.md` is the project's record of which template features it has, where
they came from, and when they were last updated. Its columns:

- **Feature ID** is the ID from the template's feature list (`registry`, `publish`, ...).
- **Template commit** is the template commit the files were copied from (use the full hash).
  All files of a feature share one commit.
- **Updated** is the date of that copy.
- **Local changes** names any file of the feature the project edited after copying, and why.
  Write `none` when there are none. Prefer a subclass or configuration over editing a
  **copy as is** file.

Where this project already had its own version of a feature before the template existed, or
a file that began as a copy of the template's, the row says so under "Local changes" until it
is replaced by the template's version.
