"""Portable publication inventories, export planning, and Drive publishing.

Dry runs never contact Drive. A prior manifest describes expected remote state,
not independently verified current Drive contents.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath
from typing import Any


class ManifestError(ValueError):
    """A publication cannot be validated or safely planned."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _require(condition, message):
    if not condition:
        raise ManifestError(message)


def _keys(value, required, optional=()):
    _require(isinstance(value, dict), 'Expected an object')
    _require(set(required) <= value.keys(), f'Missing fields: {set(required) - value.keys()}')
    _require(value.keys() <= set(required) | set(optional), 'Unknown manifest fields')


def _path(value):
    _require(isinstance(value, str) and bool(value), 'File path must be a nonempty string')
    path = PurePosixPath(value)
    _require(not path.is_absolute() and path.as_posix() == value
             and all(part not in ('.', '..') for part in path.parts)
             and '\\' not in value and ':' not in value and '\x00' not in value,
             f'Unsafe or noncanonical relative path: {value!r}')
    _require(value != '.', 'File path cannot be a directory marker')


def validate_manifest(value: object) -> dict:
    """Validate the v1 contract; reject unknown fields and unsafe paths."""
    _keys(value, ('schema_version', 'state', 'source', 'inputs', 'outputs', 'conversion_requested'),
          ('publication',))
    assert isinstance(value, dict)
    _require(type(value['schema_version']) is int and value['schema_version'] == 1,
             'Unsupported schema_version (expected 1)')
    _require(value['state'] in ('draft', 'published'), 'Unsupported manifest state')
    _require(type(value['conversion_requested']) is bool, 'conversion_requested must be boolean')
    source = value['source']
    _keys(source, ('repository', 'git_commit', 'dirty', 'status'))
    _require(source['repository'] is None or isinstance(source['repository'], str)
             and bool(source['repository']), 'repository must be a string or null')
    _require(isinstance(source['git_commit'], str)
             and re.fullmatch(r'[0-9a-f]{40}|[0-9a-f]{64}', source['git_commit']) is not None,
             'git_commit must be a full Git object hash')
    _require(type(source['dirty']) is bool, 'dirty must be boolean')
    _require(isinstance(source['status'], list)
             and all(isinstance(item, str) and item for item in source['status']),
             'status must be a list of nonempty strings')
    _require(source['dirty'] == bool(source['status']), 'dirty and status disagree')
    for section in ('inputs', 'outputs'):
        _keys(value[section], ('folder_id', 'files'))
        folder = value[section]['folder_id']
        _require(folder is None or isinstance(folder, str) and bool(folder.strip()),
                 'folder_id must be a nonempty string or null')
        files = value[section]['files']
        _require(isinstance(files, list), 'files must be a list')
        seen = set()
        for entry in files:
            _keys(entry, ('path', 'size_bytes', 'sha256'), ('file_id',))
            _path(entry['path'])
            _require(entry['path'] not in seen, f'Duplicate path: {entry["path"]}')
            seen.add(entry['path'])
            _require(type(entry['size_bytes']) is int and entry['size_bytes'] >= 0,
                     'size_bytes must be a nonnegative integer')
            _require(isinstance(entry['sha256'], str)
                     and re.fullmatch(r'[0-9a-f]{64}', entry['sha256']) is not None,
                     'sha256 must be 64 lowercase hex characters')
            if 'file_id' in entry:
                _require(isinstance(entry['file_id'], str) and bool(entry['file_id'].strip()),
                         'file_id must be a nonempty string')
    if value['state'] == 'published':
        _require('publication' in value, 'Published manifest requires publication metadata')
        publication = value['publication']
        _keys(publication, ('id', 'created_at', 'originals_folder_id', 'manifest_file_id',
                            'integrity', 'reproducible'), ('updated_at',))
        for key in ('id', 'created_at', 'originals_folder_id', 'manifest_file_id', 'updated_at'):
            if key not in publication:
                continue
            _require(isinstance(publication[key], str) and bool(publication[key].strip()),
                     f'publication.{key} must be a nonempty string')
        _require(publication['integrity'] == 'sha256-verified'
                 and publication['reproducible'] is False,
                 'Published originals must be verified; full reproduction is not implemented')
        _require(value['outputs']['folder_id'] is not None
                 and all('file_id' in entry for entry in value['outputs']['files']),
                 'Published originals require remote folder and file IDs')
        _require(all('file_id' in entry for entry in value['inputs']['files']),
                 'Published inputs require remote file IDs')
        _require(value['conversion_requested'] is False,
                 'Published browsing copies are not implemented yet')
    else:
        _require('publication' not in value, 'Draft cannot contain completed publication metadata')
    return value


def _load_json(path: Path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            _require(key not in result, f'Duplicate JSON key: {key}')
            result[key] = value
        return result
    content = sys.stdin.read() if str(path) == '-' else path.read_text(encoding='utf-8')
    return json.loads(content, object_pairs_hook=unique)


def load_manifest(path: Path) -> dict:
    return validate_manifest(_load_json(path))


def validate_document(path: Path) -> dict:
    """Accept CLI output or a standalone manifest; validate manifest structure."""
    value = _load_json(path)
    wrapped = isinstance(value, dict) and 'manifest' in value
    kind = 'manifest'
    if wrapped:
        if value.get('dry_run') is True:
            _keys(value, ('dry_run', 'remote_checked', 'reproducible', 'blockers', 'actions', 'manifest'))
            _require(value['remote_checked'] is False and value['reproducible'] is False,
                     'Unsupported publication plan flags')
            _require(isinstance(value['actions'], list) and isinstance(value['blockers'], list),
                     'Plan actions and blockers must be lists')
            kind = 'publication plan'
        else:
            _keys(value, ('dry_run', 'remote_checked', 'reproducible', 'folder_id', 'folder_url',
                          'manifest_file_id', 'manifest'))
            _require(value['dry_run'] is False and value['remote_checked'] is True
                     and value['reproducible'] is False, 'Unsupported publication result flags')
            kind = 'publication result'
        value = value['manifest']
    validate_manifest(value)
    return {'valid': True, 'state': value['state'], 'validated': 'manifest structure', 'input': kind}


def inventory(root: Path) -> list[dict]:
    root = root.expanduser().resolve()
    _require(root.is_dir(), f'Not a directory: {root}')
    records = []
    for path in sorted(root.rglob('*')):
        _require(not path.is_symlink(), f'Symlinks are not supported in inventories: {path}')
        if path.is_dir():
            continue
        _require(path.is_file(), f'Not a regular file: {path}')
        relative = path.relative_to(root).as_posix()
        _path(relative)
        before = path.stat()
        checksum = sha256(path)
        after = path.stat()
        _require((before.st_size, before.st_mtime_ns, before.st_ino)
                 == (after.st_size, after.st_mtime_ns, after.st_ino),
                 f'File changed while hashing: {path}')
        records.append({'path': relative, 'size_bytes': after.st_size, 'sha256': checksum})
    return records


def git_source(repo: Path, allow_dirty: bool = False) -> dict:
    def git(*args):
        return subprocess.check_output(['git', '-C', str(repo), *args], stderr=subprocess.PIPE).decode().strip()
    commit = git('rev-parse', '--verify', 'HEAD')
    # NUL-delimited status retains filenames containing newlines and includes
    # staged, unstaged, and untracked files (ordinary Git ignores still apply).
    raw = subprocess.check_output(['git', '--no-optional-locks', '-C', str(repo), 'status', '--porcelain=v1',
                                   '-z', '--untracked-files=all'], stderr=subprocess.PIPE)
    status = [entry.decode('utf-8', errors='replace') for entry in raw.split(b'\0') if entry]
    _require(not status or allow_dirty,
             'Repository has uncommitted files (including untracked files). '
             'Commit them or pass --allow-dirty. A dirty checkout cannot be reproduced from its Git hash alone.')
    try:
        repository = git('remote', 'get-url', 'origin')
    except subprocess.CalledProcessError:
        repository = None
    return {'repository': repository, 'git_commit': commit, 'dirty': bool(status), 'status': status}


def build_manifest(repo: Path, outputs: Path, *, inputs: Path | None = None,
                   input_folder_id: str | None = None, output_folder_id: str | None = None,
                   allow_dirty: bool = False, convert: bool = False) -> dict:
    return validate_manifest({
        'schema_version': 1, 'state': 'draft', 'source': git_source(repo, allow_dirty),
        'inputs': {'folder_id': input_folder_id, 'files': inventory(inputs) if inputs else []},
        'outputs': {'folder_id': output_folder_id, 'files': inventory(outputs)},
        'conversion_requested': convert,
    })


def export_plan(manifest: dict, previous: dict | None = None) -> dict:
    validate_manifest(manifest)
    if previous is not None:
        validate_manifest(previous)
        _require(previous['outputs']['folder_id'] == manifest['outputs']['folder_id']
                 and manifest['outputs']['folder_id'] is not None,
                 'Previous inventory must name the same non-null output folder_id')
    old = {item['path']: item for item in previous['outputs']['files']} if previous else {}
    actions = []
    paths = {item['path'] for item in manifest['outputs']['files']}
    for item in manifest['outputs']['files']:
        prior = old.get(item['path'])
        unchanged = prior is not None and all(prior[key] == item[key] for key in ('sha256', 'size_bytes'))
        actions.append({'path': item['path'], 'action': 'skip' if unchanged else 'update' if prior else 'upload',
                        'basis': 'previous manifest only; remote state unchecked' if prior else 'no previous record'})
        if manifest['conversion_requested']:
            suffix = PurePosixPath(item['path']).suffix.lower()
            target = {'.docx': 'Google Docs', '.csv': 'Google Sheets', '.tsv': 'Google Sheets'}.get(suffix)
            if target:
                actions.append({'path': item['path'], 'action': 'convert', 'target': target,
                                'basis': 'conversion state unchecked; execution deferred'})
    for path in sorted(old.keys() - paths):
        actions.append({'path': path, 'action': 'preserve', 'basis': 'previously published; no deletion'})
    blockers = ['Draft only: execution/environment provenance and remote readback are not yet recorded.']
    if manifest['source']['dirty']:
        blockers.append('Uncommitted source cannot be reconstructed from git_commit.')
    if not manifest['source']['repository']:
        blockers.append('Source repository URL is missing.')
    if not manifest['inputs']['files'] or not manifest['inputs']['folder_id']:
        blockers.append('Complete input inventory and Drive input folder are required for reproduction.')
    if any('file_id' not in entry for entry in manifest['inputs']['files']):
        blockers.append('Exact remote input file IDs have not been resolved.')
    if not manifest['outputs']['folder_id']:
        blockers.append('Output destination has not been selected.')
    return {'dry_run': True, 'remote_checked': False, 'reproducible': False,
            'blockers': blockers, 'actions': actions, 'manifest': manifest}


def save_manifest(manifest: dict, directory: Path) -> Path:
    """Write a validated draft into a new or empty local directory."""
    validate_manifest(manifest)
    directory = directory.expanduser()
    _require(not directory.is_symlink(), f'Output directory cannot be a symlink: {directory}')
    directory.mkdir(parents=True, exist_ok=True)
    _require(not any(directory.iterdir()), f'Output directory must be empty: {directory}')
    destination = directory / 'publication.json'
    with destination.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    return destination


def main() -> None:
    result: dict[str, Any]
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    auth = commands.add_parser('auth', help='Log in to Google Drive using a desktop OAuth client')
    auth.add_argument('--client-secrets', type=Path, required=True)
    auth.add_argument('--token-file', type=Path)
    validate = commands.add_parser('validate', help='Validate the manifest in a draft or publication plan')
    validate.add_argument('manifest', type=Path, help='JSON file, or - for stdin')
    publish = commands.add_parser('publish', help='Publish originals to a new Drive folder, or preview')
    publish.add_argument('outputs', type=Path)
    publish.add_argument('--output-dir', type=Path,
                         help='Local manifest/recovery directory; required except for dry runs')
    publish.add_argument('--dry-run', action='store_true',
                         help='Print a plan without writing files or contacting Drive')
    publish.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    publish.add_argument('--inputs', type=Path)
    publish.add_argument('--input-folder-id')
    publish.add_argument('--output-folder-id')
    publish.add_argument('--drive-parent', help='Parent Drive folder ID or URL for a new publication')
    publish.add_argument('--folder-name', help='Name of the new publication folder')
    publish.add_argument('--token-file', type=Path)
    publish.add_argument('--resume', action='store_true', help='Resume using --output-dir/upload-state.json')
    publish.add_argument('--previous-manifest', type=Path)
    publish.add_argument('--allow-dirty', action='store_true')
    publish.add_argument('--convert', action='store_true')
    publish.add_argument('--manifest-only', action='store_true',
                         help='Print only the draft manifest (for saving and validation)')
    verify = commands.add_parser('verify', help='Verify local/Drive files by folder or publication manifest')
    verify.add_argument('local', type=Path, nargs='?', help='Optional local folder to compare')
    verify.add_argument('--drive-folder', help='Drive folder ID or URL (folder mode)')
    verify.add_argument('--manifest', type=Path,
                        help='Published manifest; verifies its recorded Drive file IDs and checksums')
    verify.add_argument('--token-file', type=Path)
    verify.add_argument('--report', type=Path, help='Optional local path for the JSON verification report')
    args = parser.parse_args()
    verification_failed = False
    try:
        if args.command == 'auth':
            from .drive_transport import DEFAULT_TOKEN, authenticate
            authenticate(args.client_secrets, args.token_file or DEFAULT_TOKEN)
            result = {'authenticated': True}
        elif args.command == 'validate':
            result = validate_document(args.manifest)
        elif args.command == 'verify':
            from .drive_transport import DEFAULT_TOKEN, DriveTransport, folder_id
            from .drive_publication import verify_folder, verify_manifest
            drive = DriveTransport.from_token(args.token_file or DEFAULT_TOKEN)
            if args.manifest:
                _require(not args.drive_folder,
                         '--drive-folder is only used without --manifest')
                result = verify_manifest(drive, args.manifest, args.local)
            else:
                _require(args.local is not None and args.drive_folder,
                         'Provide LOCAL --drive-folder, or --manifest [LOCAL]')
                assert args.local is not None and args.drive_folder is not None
                result = verify_folder(drive, args.local, folder_id(args.drive_folder))
            verification_failed = not result['verified']
        else:
            if not args.dry_run:
                _require(args.output_dir is not None,
                         'Publishing requires --output-dir for the manifest and recovery journal')
                if args.previous_manifest:
                    _require(bool(args.output_folder_id),
                             'Updating a publication requires --output-folder-id')
                else:
                    _require(bool(args.drive_parent and args.folder_name),
                             'Creating a publication requires --drive-parent and --folder-name')
                _require(not args.convert, '--convert is not implemented yet; use --dry-run to preview conversions')
                _require(bool(args.previous_manifest) == bool(args.output_folder_id),
                         'Updating a publication requires both --previous-manifest and --output-folder-id')
            if args.output_folder_id:
                from .drive_transport import folder_id
                args.output_folder_id = folder_id(args.output_folder_id)
            if args.output_dir is not None:
                destination = args.output_dir.expanduser().resolve()
                for source in (args.outputs, args.inputs):
                    if source is not None:
                        root = source.expanduser().resolve()
                        _require(not destination.is_relative_to(root),
                                 'Output directory must be outside inventoried source directories')
                _require(not args.output_dir.expanduser().is_symlink(),
                         'Output directory cannot be a symlink')
                if destination.exists():
                    _require(destination.is_dir(),
                             f'Output destination must be a directory: {destination}')
                    if not args.dry_run and not args.resume:
                        _require(not any(destination.iterdir()),
                                 f'Output directory must be empty: {destination}')
            manifest = build_manifest(args.repo, args.outputs, inputs=args.inputs,
                                      input_folder_id=args.input_folder_id,
                                      output_folder_id=args.output_folder_id,
                                      allow_dirty=args.allow_dirty, convert=args.convert)
            previous = load_manifest(args.previous_manifest) if args.previous_manifest else None
            result = export_plan(manifest, previous)
            if args.dry_run and args.drive_parent:
                from .drive_transport import folder_id
                _require(bool(args.folder_name and args.folder_name.strip()),
                         '--drive-parent requires --folder-name')
                print(f'Would create Drive folder {args.folder_name!r} under '
                      f'{folder_id(args.drive_parent)}', file=sys.stderr)
            if not args.dry_run:
                from .drive_publication import publish_originals, update_publication
                from .drive_transport import DEFAULT_TOKEN, DriveTransport, folder_id
                drive = DriveTransport.from_token(args.token_file or DEFAULT_TOKEN)
                if args.previous_manifest:
                    result = update_publication(
                        drive, manifest, load_manifest(args.previous_manifest),
                        args.previous_manifest, args.outputs, args.output_dir,
                        folder_id(args.output_folder_id), resume=args.resume)
                else:
                    parent_id = folder_id(args.drive_parent)
                    result = publish_originals(drive, manifest, args.outputs, args.output_dir,
                                               parent_id, args.folder_name, resume=args.resume)
                manifest = result['manifest']
            if args.manifest_only:
                result = manifest
        if args.command == 'verify' and args.report:
            from .drive_transport import atomic_json
            atomic_json(args.report.expanduser(), result)
        print(json.dumps(result, indent=2, sort_keys=True))
        if verification_failed:
            raise SystemExit(1)
    except (ManifestError, OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f'Publication error: {error}', file=sys.stderr)
        raise SystemExit(2) from None
    except Exception as error:
        # Google HTTP/auth errors can embed credential-bearing request URLs.
        # Keep their raw representation out of logs; preserve the traceback
        # only for unexpected programming errors.
        from google.auth.exceptions import GoogleAuthError
        from googleapiclient.errors import HttpError
        if isinstance(error, HttpError):
            print(f'Publication error: Google Drive HTTP {error.resp.status}. '
                  'Check folder access/API setup; use --resume after correcting the problem.', file=sys.stderr)
        elif isinstance(error, GoogleAuthError):
            print('Publication error: Google login failed; run poe publish-auth again.', file=sys.stderr)
        else:
            raise
        raise SystemExit(2) from None


if __name__ == '__main__':
    main()
