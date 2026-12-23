"""Publish an immutable set of originals and commit its manifest last."""
from __future__ import annotations

import copy
import fcntl
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from .drive_transport import FOLDER_MIME, atomic_json
from .publication import ManifestError, inventory, sha256, validate_manifest


def verify_remote(drive, path: Path, record: dict, parent_id: str) -> None:
    metadata = drive.metadata(record['file_id'])
    if (not metadata or metadata.get('trashed')
            or metadata.get('name') != path.name
            or parent_id not in metadata.get('parents', [])
            or metadata.get('mimeType', '').startswith('application/vnd.google-apps.')
            or int(metadata.get('size', -1)) != record['size_bytes']
            or drive.remote_sha256(record['file_id']) != record['sha256']):
        raise ManifestError(f'Remote verification failed: {record["path"]}')


def index_remote(drive, root_id: str) -> tuple[dict[str, dict], dict[str, str]]:
    """Map unique recursive relative paths to Drive files and folders."""
    files: dict[str, dict] = {}
    folders = {'': root_id}
    stack = [(root_id, '')]
    while stack:
        folder_id, prefix = stack.pop()
        for metadata in drive.list_children(folder_id):
            name = metadata.get('name')
            if (not isinstance(name, str) or not name or name in ('.', '..')
                    or '/' in name or '\\' in name):
                raise ManifestError(f'Unsafe remote filename under {prefix or "."}')
            path = f'{prefix}/{name}' if prefix else name
            if metadata.get('mimeType') == FOLDER_MIME:
                if path in folders:
                    raise ManifestError(f'Duplicate remote folder path: {path}')
                folders[path] = metadata['id']
                stack.append((metadata['id'], path))
            else:
                if path in files:
                    raise ManifestError(f'Duplicate remote file path: {path}')
                files[path] = metadata
    return files, folders


def verify_folder(drive, local: Path, remote_folder_id: str) -> dict:
    """Compare the full recursive contents of a local and Drive folder."""
    local_records = {item['path']: item for item in inventory(local)}
    remote_records, _ = index_remote(drive, remote_folder_id)
    results = []
    for path in sorted(local_records.keys() | remote_records.keys()):
        local_item = local_records.get(path)
        remote = remote_records.get(path)
        if local_item is None:
            results.append({'path': path, 'status': 'remote_only', 'file_id': remote_records[path]['id']})
        elif remote is None:
            results.append({'path': path, 'status': 'missing_remote'})
        elif remote.get('mimeType', '').startswith('application/vnd.google-apps.'):
            results.append({'path': path, 'status': 'unable_to_verify',
                            'reason': 'native Google file has no comparable original bytes'})
        elif int(remote.get('size', -1)) != local_item['size_bytes']:
            results.append({'path': path, 'status': 'changed', 'reason': 'size differs',
                            'local_sha256': local_item['sha256'], 'remote_size_bytes': remote.get('size')})
        else:
            remote_hash = drive.remote_sha256(remote['id'])
            results.append({'path': path,
                            'status': 'matching' if remote_hash == local_item['sha256'] else 'changed',
                            'local_sha256': local_item['sha256'], 'remote_sha256': remote_hash,
                            'file_id': remote['id']})
    counts: dict[str, int] = {}
    for item in results:
        counts[item['status']] = counts.get(item['status'], 0) + 1
    return {'verified': all(item['status'] == 'matching' for item in results),
            'local_folder': str(local.expanduser().resolve()), 'drive_folder_id': remote_folder_id,
            'counts': counts, 'files': results}


def verify_manifest(drive, manifest_path: Path, local: Path | None = None) -> dict:
    """Verify the remote publication against the manifest's file IDs and hashes."""
    from .publication import load_manifest

    manifest_path = manifest_path.expanduser().resolve()
    manifest = load_manifest(manifest_path)
    if manifest['state'] != 'published':
        raise ManifestError('Manifest-based Drive verification requires state: published')
    publication = manifest['publication']
    root_id = manifest['outputs']['folder_id']
    originals_id = publication['originals_folder_id']
    root = drive.metadata(root_id)
    originals = drive.metadata(originals_id)
    if (not root or root.get('trashed') or root.get('mimeType') != FOLDER_MIME
            or not originals or originals.get('trashed') or originals.get('mimeType') != FOLDER_MIME
            or root_id not in originals.get('parents', [])):
        raise ManifestError('Publication folders are missing or no longer match the manifest')

    remote_records, _ = index_remote(drive, originals_id)
    expected = {item['path']: item for item in manifest['outputs']['files']}
    results = []
    local_records = {item['path']: item for item in inventory(local)} if local else None
    for path in sorted(expected.keys() | remote_records.keys()):
        item = expected.get(path)
        remote = remote_records.get(path)
        if item is None:
            results.append({'path': path, 'status': 'remote_only', 'file_id': remote_records[path]['id']})
            continue
        if remote is None:
            results.append({'path': path, 'status': 'missing_remote',
                            'expected_file_id': item['file_id']})
            continue
        if remote['id'] != item['file_id']:
            results.append({'path': path, 'status': 'wrong_file_id',
                            'expected_file_id': item['file_id'], 'actual_file_id': remote['id']})
            continue
        if remote.get('mimeType', '').startswith('application/vnd.google-apps.'):
            results.append({'path': path, 'status': 'unable_to_verify',
                            'reason': 'manifest expects original file bytes'})
            continue
        if int(remote.get('size', -1)) != item['size_bytes']:
            results.append({'path': path, 'status': 'changed', 'reason': 'size differs',
                            'expected_size_bytes': item['size_bytes'], 'remote_size_bytes': remote.get('size')})
            continue
        remote_hash = drive.remote_sha256(item['file_id'])
        entry = {'path': path, 'file_id': item['file_id'], 'expected_sha256': item['sha256'],
                 'remote_sha256': remote_hash,
                 'status': 'matching' if remote_hash == item['sha256'] else 'changed'}
        if local_records is not None:
            local_item = local_records.get(path)
            if local_item is None:
                entry['local_status'] = 'missing_local'
                entry['status'] = 'changed'
            else:
                entry['local_sha256'] = local_item['sha256']
                if local_item['sha256'] != item['sha256']:
                    entry['local_status'] = 'changed'
                    entry['status'] = 'changed'
                else:
                    entry['local_status'] = 'matching'
        results.append(entry)
    if local_records is not None:
        for path in sorted(local_records.keys() - expected.keys()):
            results.append({'path': path, 'status': 'local_only',
                            'local_sha256': local_records[path]['sha256']})

    manifest_id = publication['manifest_file_id']
    remote_manifest = drive.metadata(manifest_id)
    manifest_hash = sha256(manifest_path)
    if (not remote_manifest or remote_manifest.get('trashed')
            or remote_manifest.get('name') != 'publication.json'
            or root_id not in remote_manifest.get('parents', [])):
        manifest_status = 'missing_remote'
    elif (int(remote_manifest.get('size', -1)) != manifest_path.stat().st_size
          or drive.remote_sha256(manifest_id) != manifest_hash):
        manifest_status = 'changed'
    else:
        manifest_status = 'matching'
    counts: dict[str, int] = {}
    for record in results:
        counts[record['status']] = counts.get(record['status'], 0) + 1
    counts['manifest_' + manifest_status] = 1
    return {'verified': all(item['status'] == 'matching' for item in results)
            and manifest_status == 'matching',
            'manifest_path': str(manifest_path), 'manifest_file_id': manifest_id,
            'drive_folder_id': root_id, 'originals_folder_id': originals_id,
            'local_folder': str(local.expanduser().resolve()) if local else None,
            'manifest_status': manifest_status, 'counts': counts, 'files': results}


def publish_originals(drive, manifest: dict, source: Path, directory: Path,
                      parent_id: str, name: str, *, resume: bool = False) -> dict:
    """Use a local journal and preallocated IDs to recover interrupted creates.

    Completed files are reverified on resume. An unfinished file restarts its
    upload; individual transient chunk retries are handled by the Drive client.
    """
    validate_manifest(manifest)
    if manifest['state'] != 'draft' or manifest['conversion_requested']:
        raise ManifestError('This phase publishes draft originals only; --convert is not implemented yet')
    if not name.strip() or '/' in name or '\x00' in name:
        raise ManifestError('New folder name must be nonempty and contain no slash or NUL')
    source = source.expanduser().resolve()
    directory = directory.expanduser()
    if directory.is_symlink():
        raise ManifestError('Output directory cannot be a symlink')
    directory = directory.resolve()
    if directory.is_relative_to(source):
        raise ManifestError('Output directory must be outside the source directory')
    if inventory(source) != manifest['outputs']['files']:
        raise ManifestError('Source inventory changed before publishing')
    if not resume and directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise ManifestError(f'Output directory must be empty: {directory}')
    if resume and not (directory / 'upload-state.json').is_file():
        raise ManifestError('--resume requires an existing upload-state.json')
    directory.mkdir(parents=True, exist_ok=True)
    # flock is released even after a process crash; no stale lock cleanup needed.
    with (directory / '.publish.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ManifestError('Another publisher is using this output directory') from error
        journal = directory / 'upload-state.json'
        if resume:
            state = json.loads(journal.read_text(encoding='utf-8'))
            if (state.get('version') != 1 or state.get('draft') != manifest
                    or state.get('source') != str(source) or state.get('parent_id') != parent_id
                    or state.get('name') != name):
                raise ManifestError('Resume arguments, Git identity, or source inventory differ from the saved plan')
        else:
            if any(path.name != '.publish.lock' for path in directory.iterdir()):
                raise ManifestError('Output directory is no longer empty')
            state = {'version': 1, 'draft': manifest, 'source': str(source), 'parent_id': parent_id,
                     'name': name, 'publication_id': str(uuid.uuid4()),
                     'created_at': datetime.now(timezone.utc).isoformat(), 'ids': {}}
            atomic_json(journal, state)

        def identifier(key):
            if key not in state['ids']:
                state['ids'][key] = drive.new_id()
                atomic_json(journal, state)
            return state['ids'][key]

        parent = drive.metadata(parent_id)
        if (not parent or parent.get('trashed') or parent.get('mimeType') != FOLDER_MIME
                or not parent.get('capabilities', {}).get('canAddChildren')):
            raise ManifestError('Drive parent is missing, is not a folder, or does not permit adding files')
        root_id = identifier('publication-folder')
        root = drive.ensure_folder(root_id, name, parent_id)
        originals_id = identifier('originals-folder')
        drive.ensure_folder(originals_id, 'originals', root_id)
        completed = copy.deepcopy(manifest)
        completed['outputs']['folder_id'] = root_id
        for record in completed['outputs']['files']:
            path = source / record['path']
            folder = originals_id
            relative = PurePosixPath(record['path'])
            for index, part in enumerate(relative.parts[:-1]):
                key = 'directory:' + '/'.join(relative.parts[:index + 1])
                child_id = identifier(key)
                drive.ensure_folder(child_id, part, folder)
                folder = child_id
            record['file_id'] = identifier('file:' + record['path'])
            # Rehash before/after upload; symlinks and added/removed files are
            # also rejected by the final full inventory check.
            if path.is_symlink() or sha256(path) != record['sha256']:
                raise ManifestError(f'Source file changed: {record["path"]}')
            print(f'Uploading/verifying {record["path"]}', file=sys.stderr)
            drive.upload(path, record['file_id'], path.name, folder)
            verify_remote(drive, path, record, folder)
            if sha256(path) != record['sha256']:
                raise ManifestError(f'Source file changed during upload: {record["path"]}')
        if inventory(source) != manifest['outputs']['files']:
            raise ManifestError('Source inventory changed during publication')
        # Recheck all originals immediately before publishing the completion record.
        for record in completed['outputs']['files']:
            parent_parts = PurePosixPath(record['path']).parts[:-1]
            folder = state['ids']['directory:' + '/'.join(parent_parts)] if parent_parts else originals_id
            verify_remote(drive, source / record['path'], record, folder)
        manifest_id = identifier('manifest')
        completed['state'] = 'published'
        completed['publication'] = {
            'id': state['publication_id'], 'created_at': state['created_at'],
            'originals_folder_id': originals_id, 'manifest_file_id': manifest_id,
            'integrity': 'sha256-verified', 'reproducible': False,
        }
        validate_manifest(completed)
        # Local completion record is atomic and deterministic across retries.
        local_manifest = directory / 'publication.json'
        atomic_json(local_manifest, completed)
        expected = {'path': 'publication.json', 'file_id': manifest_id,
                    'size_bytes': local_manifest.stat().st_size, 'sha256': sha256(local_manifest)}
        drive.upload(local_manifest, manifest_id, 'publication.json', root_id)
        verify_remote(drive, local_manifest, expected, root_id)
        state['complete'] = True
        atomic_json(journal, state)
        return {'dry_run': False, 'remote_checked': True, 'reproducible': False,
                'folder_id': root_id, 'folder_url': root.get('webViewLink'),
                'manifest_file_id': manifest_id, 'manifest': completed}


def update_publication(drive, manifest: dict, previous: dict, previous_path: Path,
                       source: Path, directory: Path, root_id: str, *,
                       resume: bool = False) -> dict:
    """Update changed originals only after checking all recorded remote state."""
    validate_manifest(manifest)
    validate_manifest(previous)
    if manifest['state'] != 'draft' or previous['state'] != 'published':
        raise ManifestError('An update requires a draft and a completed published manifest')
    if manifest['conversion_requested']:
        raise ManifestError('--convert is not implemented for publication updates')
    if previous['outputs']['folder_id'] != root_id:
        raise ManifestError('The previous manifest does not identify this Drive publication folder')
    source = source.expanduser().resolve()
    previous_path = previous_path.expanduser().resolve()
    directory = directory.expanduser()
    if directory.is_symlink():
        raise ManifestError('Output directory cannot be a symlink')
    directory = directory.resolve()
    if directory.is_relative_to(source):
        raise ManifestError('Output directory must be outside the source directory')
    if inventory(source) != manifest['outputs']['files']:
        raise ManifestError('Source inventory changed before updating')
    journal = directory / 'update-state.json'
    if resume and not journal.is_file():
        raise ManifestError('--resume requires an existing update-state.json')
    if not resume and directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise ManifestError(f'Output directory must be empty: {directory}')
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.publish.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ManifestError('Another publisher is using this output directory') from error
        if resume:
            state = json.loads(journal.read_text(encoding='utf-8'))
            if (state.get('version') != 1 or state.get('draft') != manifest
                    or state.get('previous') != previous or state.get('root_id') != root_id
                    or state.get('source') != str(source)):
                raise ManifestError('Resume arguments, Git identity, or source inventory differ from the saved update plan')
        else:
            if any(path.name != '.publish.lock' for path in directory.iterdir()):
                raise ManifestError('Output directory is no longer empty')
            state = {'version': 1, 'draft': manifest, 'previous': previous, 'root_id': root_id,
                     'source': str(source), 'preflight_done': False, 'ids': {}, 'folders': {},
                     'updated_at': datetime.now(timezone.utc).isoformat()}
            atomic_json(journal, state)

        root = drive.metadata(root_id)
        publication = previous['publication']
        if (not root or root.get('trashed') or root.get('mimeType') != FOLDER_MIME
                or not root.get('capabilities', {}).get('canAddChildren')):
            raise ManifestError('Existing Drive publication folder is missing or does not permit updates')
        originals_id = publication['originals_folder_id']
        manifest_id = publication['manifest_file_id']
        originals_meta = drive.metadata(originals_id)
        if (not originals_meta or originals_meta.get('mimeType') != FOLDER_MIME
                or root_id not in originals_meta.get('parents', [])):
            raise ManifestError('Originals folder no longer belongs to this publication')

        remote_files, remote_folders = index_remote(drive, originals_id)
        old_by_path = {item['path']: item for item in previous['outputs']['files']}
        new_by_path = {item['path']: item for item in manifest['outputs']['files']}
        if not state['preflight_done']:
            old_manifest = drive.metadata(manifest_id)
            if (not old_manifest or old_manifest.get('name') != 'publication.json'
                    or root_id not in old_manifest.get('parents', [])
                    or drive.remote_sha256(manifest_id) != sha256(previous_path)):
                raise ManifestError('Remote publication manifest changed since the supplied previous manifest')
            for path, record in old_by_path.items():
                remote = remote_files.get(path)
                parent_path = PurePosixPath(path).parent.as_posix()
                parent_path = '' if parent_path == '.' else parent_path
                expected_parent = remote_folders.get(parent_path)
                if (not remote or remote.get('id') != record['file_id']
                        or remote.get('mimeType', '').startswith('application/vnd.google-apps.')
                        or remote.get('size') is None
                        or int(remote['size']) != record['size_bytes']
                        or remote.get('parents', [None])[0] != expected_parent
                        or drive.remote_sha256(record['file_id']) != record['sha256']):
                    raise ManifestError(f'Remote file changed since the previous publication: {path}')
            for path in new_by_path.keys() - old_by_path.keys():
                if path in remote_files:
                    raise ManifestError(f'New local path conflicts with an untracked remote file: {path}')
            state['preflight_done'] = True
            atomic_json(journal, state)

        def identifier(key):
            if key not in state['ids']:
                state['ids'][key] = drive.new_id()
                atomic_json(journal, state)
            return state['ids'][key]

        # Retain existing directory IDs and create new directories only as needed.
        for path, folder_id in remote_folders.items():
            state['folders'].setdefault(path, folder_id)
        atomic_json(journal, state)
        completed = copy.deepcopy(manifest)
        completed['outputs']['folder_id'] = root_id
        changed_paths = []
        for record in completed['outputs']['files']:
            relative = PurePosixPath(record['path'])
            parent_path = '' if str(relative.parent) == '.' else relative.parent.as_posix()
            current = ''
            parent_id = originals_id
            for part in PurePosixPath(parent_path).parts if parent_path else ():
                current = f'{current}/{part}' if current else part
                if current not in state['folders']:
                    child_id = identifier('folder:' + current)
                    drive.ensure_folder(child_id, part, parent_id)
                    state['folders'][current] = child_id
                    atomic_json(journal, state)
                parent_id = state['folders'][current]
            path = record['path']
            prior = old_by_path.get(path)
            file_id = prior['file_id'] if prior else identifier('file:' + path)
            record['file_id'] = file_id
            if prior is None or prior['sha256'] != record['sha256']:
                changed_paths.append(path)
            local_path = source / path
            if local_path.is_symlink() or sha256(local_path) != record['sha256']:
                raise ManifestError(f'Source file changed: {path}')
            existing = drive.metadata(file_id)
            if prior and prior['sha256'] == record['sha256']:
                verify_remote(drive, local_path, record, parent_id)
                continue
            if existing:
                if (existing.get('name') != relative.name
                        or parent_id not in existing.get('parents', [])):
                    raise ManifestError(f'Remote file location changed during update: {path}')
                if drive.remote_sha256(file_id) != record['sha256']:
                    if prior and drive.remote_sha256(file_id) != prior['sha256']:
                        raise ManifestError(f'Remote file was edited during update: {path}')
                    drive.upload(local_path, file_id, relative.name, parent_id, update=True)
            else:
                if prior:
                    raise ManifestError(f'Remote file disappeared during update: {path}')
                drive.upload(local_path, file_id, relative.name, parent_id)
            verify_remote(drive, local_path, record, parent_id)
            if sha256(local_path) != record['sha256']:
                raise ManifestError(f'Source file changed during update: {path}')
        if inventory(source) != manifest['outputs']['files']:
            raise ManifestError('Source inventory changed during update')
        completed['state'] = 'published'
        completed['publication'] = copy.deepcopy(publication)
        completed['publication']['updated_at'] = state['updated_at']
        validate_manifest(completed)
        local_manifest = directory / 'publication.json'
        atomic_json(local_manifest, completed)
        expected = {'path': 'publication.json', 'file_id': manifest_id,
                    'size_bytes': local_manifest.stat().st_size, 'sha256': sha256(local_manifest)}
        current_remote_manifest = drive.metadata(manifest_id)
        current_hash = drive.remote_sha256(manifest_id) if current_remote_manifest else None
        old_hash = sha256(previous_path)
        if current_hash not in (old_hash, expected['sha256']):
            raise ManifestError('Remote publication manifest was edited during update')
        if current_hash != expected['sha256']:
            drive.upload(local_manifest, manifest_id, 'publication.json', root_id, update=True)
        verify_remote(drive, local_manifest, expected, root_id)
        state['complete'] = True
        atomic_json(journal, state)
        return {'dry_run': False, 'remote_checked': True, 'reproducible': False,
                'folder_id': root_id, 'folder_url': root.get('webViewLink'),
                'manifest_file_id': manifest_id, 'updated_paths': changed_paths,
                'preserved_remote_only': sorted(remote_files.keys() - new_by_path.keys()),
                'manifest': completed}


