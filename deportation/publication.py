"""Portable publication inventories and local-only export planning.

No Drive calls are made by this module. A prior manifest describes expected
remote state, not independently verified current Drive contents.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath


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
    """Validate the v1 draft contract; reject unknown fields and unsafe paths."""
    _keys(value, ('schema_version', 'state', 'source', 'inputs', 'outputs', 'conversion_requested'))
    assert isinstance(value, dict)
    _require(type(value['schema_version']) is int and value['schema_version'] == 1,
             'Unsupported schema_version (expected 1)')
    _require(value['state'] == 'draft', 'Only draft manifests are supported in this version')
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
    if wrapped:
        _keys(value, ('dry_run', 'remote_checked', 'reproducible', 'blockers', 'actions', 'manifest'))
        _require(value['dry_run'] is True and value['remote_checked'] is False
                 and value['reproducible'] is False, 'Unsupported publication plan flags')
        _require(isinstance(value['actions'], list) and isinstance(value['blockers'], list),
                 'Plan actions and blockers must be lists')
        value = value['manifest']
    validate_manifest(value)
    return {'valid': True, 'state': 'draft', 'validated': 'manifest structure',
            'input': 'publication plan' if wrapped else 'manifest'}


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
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    validate = commands.add_parser('validate', help='Validate the manifest in a draft or publication plan')
    validate.add_argument('manifest', type=Path, help='JSON file, or - for stdin')
    publish = commands.add_parser('publish', help='Plan local export without contacting Drive')
    publish.add_argument('outputs', type=Path)
    publish.add_argument('--output-dir', type=Path,
                         help='Optional proposed local directory for publication.json')
    publish.add_argument('--dry-run', action='store_true',
                         help='Print a plan without writing files or contacting Drive')
    publish.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    publish.add_argument('--inputs', type=Path)
    publish.add_argument('--input-folder-id')
    publish.add_argument('--output-folder-id')
    publish.add_argument('--previous-manifest', type=Path)
    publish.add_argument('--allow-dirty', action='store_true')
    publish.add_argument('--convert', action='store_true')
    publish.add_argument('--manifest-only', action='store_true',
                         help='Print only the draft manifest (for saving and validation)')
    args = parser.parse_args()
    try:
        if args.command == 'validate':
            result = validate_document(args.manifest)
        else:
            _require(args.dry_run,
                     'Publishing without --dry-run is not implemented yet; no files were written.')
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
            manifest = build_manifest(args.repo, args.outputs, inputs=args.inputs,
                                      input_folder_id=args.input_folder_id,
                                      output_folder_id=args.output_folder_id,
                                      allow_dirty=args.allow_dirty, convert=args.convert)
            previous = load_manifest(args.previous_manifest) if args.previous_manifest else None
            result = export_plan(manifest, previous)
            if args.manifest_only:
                result = manifest
        print(json.dumps(result, indent=2, sort_keys=True))
    except (ManifestError, OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f'Publication error: {error}', file=sys.stderr)
        raise SystemExit(2) from None


if __name__ == '__main__':
    main()
