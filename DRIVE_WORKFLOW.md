# Google Drive and local folders: a working guide

This is the recommended layout for discussion and implementation. Publishing
originals and verifying folders work today. Dataset import/selection, Google
Docs/Sheets conversion, and automatic reproduction are still planned. Examples
use a hypothetical `ice-2026-11` dataset and `macomb-2026-11-09` publication;
replace uppercase Drive IDs with real IDs. Run project commands from `code/`.

## Recommended folder structure

Keep input releases and output publications separate on Google Drive:

```text
Deportation Data/                       # shared Google Drive project folder
  inputs/
    ice-2026-11/                        # one retained input release
      dataset.json                     # planned: input inventory and checksums
      originals/                       # exact files used by notebooks
        parquet/
        data/                          # reference tables, geography, etc.
        County Jails/
  publications/
    macomb-2026-11-09/                  # one output publication
      publication.json                 # source revision, inputs, output hashes/IDs
      originals/                       # exact generated DOCX, TSV, PNG, etc.
      browse/                          # planned: derived Google Docs and Sheets
```

Use dated release names and retain the original input bytes. A filename such as
`arrests-latest.parquet` can stay unchanged inside a dated release: the enclosing
release and its hashes identify which bytes were used. Drive IDs identify folders
in commands; display names are for people and need not be unique.

Locally, keep code, downloaded datasets, generated outputs, and publication
records as siblings:

```text
DeportationData/
  code/                                # Git checkout and notebooks
  datasets/
    ice-2026-11/
      dataset.json                     # planned: copy of remote dataset manifest
      originals/
        parquet/
        data/
        County Jails/
  current-inputs -> datasets/ice-2026-11/originals/   # planned selection
  exports/
    macomb-2026-11-09/                  # generated files to publish
  publications/
    macomb-2026-11-09/                  # local publication record, not output data
      publication.json
      upload-state.json                # private recovery journal; stays local
    macomb-2026-11-09-update-01/         # separate record for an update
      publication.json
      upload-state.json
```

The recommendation to use an `originals/` payload for input releases too is a
refinement of the earlier plan. It gives both types of release the same shape
and lets folder verification compare payloads without including their manifests.
It requires no change to the existing output publication layout.

## Where do the manifest, originals, and data belong?

**Put each manifest at its release root, beside `originals/`.** The remote
`publication.json` is the completed publication record and the file a recipient
downloads to reproduce it. Keep its identical local copy in `publications/` for
verification and subsequent updates. The publisher uploads it last. A manifest
lists expected hashes; verification must also inspect the current remote files.
Checksums establish integrity against that expectation, not analytical correctness.

**Keep `originals/`.** It contains the exact bytes needed for downloads and
checksum comparisons. Google Docs and Sheets in `browse/` are convenient views
derived from those files. Native Google documents do not provide the same binary
checksums as uploaded files, so verify converted content separately. See Google's
[file checksum fields](https://developers.google.com/workspace/drive/api/reference/rest/v3/files).
Treat browsing copies as generated views; agree on a separate editing workflow
before allowing edits that the publisher might later replace.

**Keep `data/` inside the selected input payload.** Here, `data/` already means
the small reference inputs; `parquet/` holds the large source tables. Use
`datasets/` for the whole collection of input releases, and `current-inputs`
for the selected payload. This avoids overloading the existing meaning of `data`.
Keep outputs in `exports/` and leave input releases unchanged after import.

**Notebook compatibility today:** notebooks currently read `../parquet/`,
`../data/`, and `../County Jails/` relative to the checkout. Downloading into
`datasets/` or creating `current-inputs` does not yet redirect them. Keep current
working inputs in place until explicit input-root support is implemented. The
existing `County Jails/Detention Utilization /michigan.csv` path has a trailing
space in the directory name; preserve it during that transition.

## Download inputs

**Planned project commands — not implemented:** import and verify a release,
then select it for interactive notebook use:

```bash
poetry run poe inputs-import --drive-folder INPUT_RELEASE_ID --name ice-2026-11
poetry run poe inputs-use ice-2026-11
poetry run poe inputs-status
```

Import should create a new dataset directory, download into staging, verify
every required file, and mark completion only after verification. Selection
should update `current-inputs`. A notebook should resolve that selection once
when it starts; the reproduction runner should always pass an explicit root.
The exact command names are proposed.

**Available external option:** [rclone](https://rclone.org/drive/) can download a
folder now. Install it separately, run `rclone config`, and configure a Google
Drive remote named `gdrive` using its own browser login. Its credentials are
separate from `poe publish-auth`. For the recommended input layout:

```bash
rclone copy gdrive: ../datasets/ice-2026-11 \
  --drive-root-folder-id INPUT_RELEASE_ID --progress

poetry run poe publish-verify ../datasets/ice-2026-11/originals \
  --drive-folder INPUT_ORIGINALS_ID
```

Choose a new local destination. Rclone copies the folder's contents and preserves
its hierarchy; [copy](https://rclone.org/commands/rclone_copy/) can overwrite
changed destination files but does not delete extra files. This downloads and
checks a current folder snapshot; it does not validate the proposed `dataset.json`
contract or configure notebooks. If today's input folder directly contains
`parquet/`, `data/`, etc., download it into the local `originals/` directory and
verify that directory against that folder's ID instead.

## Publish generated outputs

**Available today:** preview, then publish a new release. `PUBLICATIONS_PARENT_ID`
is the shared `publications/` folder. The positional path is the directory of
generated files; `--output-dir` is the local manifest/recovery directory.

```bash
poetry run poe publish ../exports/macomb-2026-11-09 --dry-run

poetry run poe publish ../exports/macomb-2026-11-09 \
  --inputs ../datasets/ice-2026-11/originals \
  --input-folder-id INPUT_ORIGINALS_ID \
  --drive-parent PUBLICATIONS_PARENT_ID --folder-name macomb-2026-11-09 \
  --output-dir ../publications/macomb-2026-11-09
```

Publishing creates the remote release and `originals/`, uploads and verifies
files, then writes the remote and local `publication.json`. The local output
directory must be new or empty; use the same command with `--resume` after an
interruption. Source must be committed unless `--allow-dirty` is explicitly
supplied. Current publications remain marked non-reproducible because full
execution provenance is still pending; `--inputs` records a local inventory
and `--input-folder-id` records its location, without validating remote inputs.

Prefer a **new folder for a released result**. Updating a review publication is
also supported:

```bash
poetry run poe publish ../exports/macomb-2026-11-09 \
  --inputs ../datasets/ice-2026-11/originals \
  --input-folder-id INPUT_ORIGINALS_ID \
  --previous-manifest ../publications/macomb-2026-11-09/publication.json \
  --output-folder-id PUBLICATION_ROOT_ID \
  --output-dir ../publications/macomb-2026-11-09-update-01
```

Updates preserve unchanged files and detect edits to tracked remote files before
writing. Use the new local manifest for the next update. Updating an original
in place may invalidate older manifests; retaining an old local manifest alone
does not retain its old remote bytes. Browsing conversion is planned;
`--convert` currently works only for dry-run proposals.

## Verify local and remote copies

**Available today:** the same recursive folder verifier handles inputs and
outputs. Compare the local payload directory to the corresponding remote
`originals/` folder, rather than the release root:

```bash
poetry run poe publish-verify ../datasets/ice-2026-11/originals \
  --drive-folder INPUT_ORIGINALS_ID

poetry run poe publish-verify ../exports/macomb-2026-11-09 \
  --drive-folder OUTPUT_ORIGINALS_ID
```

For outputs, manifest verification additionally checks the recorded identities,
hashes, and remote manifest. Supply the local generated folder to check it too:

```bash
poetry run poe publish-verify ../exports/macomb-2026-11-09 \
  --manifest ../publications/macomb-2026-11-09/publication.json

poetry run poe publish-verify \
  --manifest ../publications/macomb-2026-11-09/publication.json
```

The second command needs no local output files. Neither mode currently verifies
the manifest's input inventory. Input verification uses folder mode until dataset
manifest verification is implemented. Results are JSON: exit 0 means all match,
1 means content differences, and 2 means an operational failure. `--report PATH`
saves a report; put it outside the directory being compared. Checks use SHA-256
metadata or downloaded bytes when necessary; native browsing copies require
separate content checks.

## Existing tools and patterns worth reusing

These sources informed the recommendation; the folder names above are our
project choices, not a Google-mandated convention. Research checked 2026-11-09.

| Tool or pattern | What it provides | Fit for this project |
| --- | --- | --- |
| [Rclone](https://rclone.org/drive/) | Drive folder transfers, native-document import/export, and checks | Closest existing tool for download/copy/verify. Consider it before adding another general transfer engine; conversion still needs our typing/content checks. |
| [DVC Google Drive remote](https://dvc.org/doc/user-guide/data-management/remote-storage/google-drive) | Versioned data storage connected to a Git workflow; downloaded data is hash-verified by default | Worth considering if dataset versioning becomes the main need. Adopting its storage/workflow would be a design change; it does not supply our Docs/Sheets publication contract. |
| [BagIt, RFC 8493](https://datatracker.ietf.org/doc/html/rfc8493) and [bagit-python](https://github.com/LibraryOfCongress/bagit-python) | A payload directory with checksum manifests; Python package creation and validation | Supports keeping metadata outside payload files. Our JSON is not a BagIt package; formal BagIt support would be optional archival interoperability. |
| [gdown](https://github.com/wkentaro/gdown) | Python/CLI download of public Drive files and folders | Useful for public distribution; insufficient for authenticated private publication, uploads, and our release contract. |

As an independent check, `rclone check LOCAL REMOTE --download` compares downloaded
content without changing either side. Its normal check uses supported hashes;
`--download` forces content comparison. See [rclone check](https://rclone.org/commands/rclone_check/).
This still does not validate our publication provenance.

Recommendation: keep the small project commands and manifest for publication and
reproduction, use rclone as an optional download tool now, and evaluate reusing it
for planned imports. The next design work is input manifests and input-root
selection; the full implementation sequence remains in the
[publication and reproduction plan](plans/DRIVE_PUBLICATION_AND_REPRODUCTION_PLAN.md).
