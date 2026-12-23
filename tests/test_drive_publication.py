"""End-to-end publishing against a stateful fake Drive; no cloud writes."""
import copy
import hashlib
import json
from unittest.mock import Mock

import pytest

from deportation.drive_publication import publish_originals
from deportation.drive_transport import DriveTransport, FOLDER_MIME, folder_id
from deportation.publication import ManifestError, inventory, load_manifest, validate_document


class FakeDrive:
    def __init__(self):
        self.items = {'parent': {'id': 'parent', 'mimeType': FOLDER_MIME,
                                 'capabilities': {'canAddChildren': True}}}
        self.bytes = {}
        self.uploads = []
        self.counter = 0
        self.fail_name = None
        self.corrupt_name = None
        self.after_upload = None

    def new_id(self):
        self.counter += 1
        return f'id-{self.counter}'

    def metadata(self, file_id):
        return self.items.get(file_id)

    def ensure_folder(self, file_id, name, parent):
        if file_id not in self.items:
            self.items[file_id] = {'id': file_id, 'name': name, 'parents': [parent],
                                   'mimeType': FOLDER_MIME, 'webViewLink': f'https://example.test/{file_id}'}
        return self.items[file_id]

    def upload(self, path, file_id, name, parent):
        if file_id in self.items:
            return
        self.uploads.append(name)
        data = path.read_bytes()
        self.bytes[file_id] = data + b'corrupt' if name == self.corrupt_name else data
        self.items[file_id] = {'id': file_id, 'name': name, 'parents': [parent],
                               'size': len(data), 'mimeType': 'application/octet-stream'}
        if self.after_upload:
            self.after_upload(path)
        if name == self.fail_name:
            raise OSError('Lost final response')

    def remote_sha256(self, file_id):
        return hashlib.sha256(self.bytes[file_id]).hexdigest()


@pytest.fixture
def publication(tmp_path):
    source = tmp_path / 'source'
    (source / 'nested').mkdir(parents=True)
    (source / 'nested' / 'table.tsv').write_text('id\n001\n')
    (source / 'report.docx').write_bytes(b'fixture')
    manifest = {'schema_version': 1, 'state': 'draft', 'conversion_requested': False,
                'source': {'repository': 'https://example.test/repo.git', 'git_commit': 'a' * 40,
                           'dirty': False, 'status': []},
                'inputs': {'folder_id': None, 'files': []},
                'outputs': {'folder_id': None, 'files': inventory(source)}}
    return FakeDrive(), manifest, source, tmp_path / 'local'


def publish(publication, **kwargs):
    drive, manifest, source, output = publication
    return publish_originals(drive, manifest, source, output, 'parent', 'Release', **kwargs)


def test_publish_originals_and_manifest_last(publication):
    drive, draft, source, output = publication
    original = copy.deepcopy(draft)
    result = publish(publication)
    assert drive.uploads == ['table.tsv', 'report.docx', 'publication.json']
    assert draft == original
    assert result['remote_checked'] and not result['reproducible']
    manifest = load_manifest(output / 'publication.json')
    assert manifest['state'] == 'published'
    for record in manifest['outputs']['files']:
        assert drive.bytes[record['file_id']] == (source / record['path']).read_bytes()
    remote_manifest = json.loads(drive.bytes[result['manifest_file_id']])
    assert remote_manifest == manifest
    assert validate_document(output / 'publication.json')['state'] == 'published'
    assert json.loads((output / 'upload-state.json').read_text())['complete']
    assert (output / 'upload-state.json').stat().st_mode & 0o077 == 0
    before = copy.deepcopy(drive.items)
    resumed = publish(publication, resume=True)
    assert resumed == result
    assert drive.items == before
    assert drive.uploads == ['table.tsv', 'report.docx', 'publication.json']


def test_lost_response_resume_uses_same_ids(publication):
    drive, _, _, output = publication
    drive.fail_name = 'table.tsv'
    with pytest.raises(OSError):
        publish(publication)
    state = json.loads((output / 'upload-state.json').read_text())
    assert not state.get('complete')
    assert 'publication.json' not in drive.uploads
    drive.fail_name = None
    publish(publication, resume=True)
    assert drive.uploads.count('table.tsv') == 1
    assert sum(item.get('name') == 'Release' for item in drive.items.values()) == 1


def test_checksum_failure_never_publishes_manifest(publication):
    drive, _, _, output = publication
    drive.corrupt_name = 'table.tsv'
    with pytest.raises(ManifestError, match='verification failed'):
        publish(publication)
    assert not (output / 'publication.json').exists()
    assert 'publication.json' not in drive.uploads
    with pytest.raises(ManifestError, match='verification failed'):
        publish(publication, resume=True)


def test_local_change_during_upload(publication):
    drive, _, _, output = publication
    drive.after_upload = lambda path: path.write_bytes(b'changed')
    with pytest.raises(ManifestError, match='changed during upload'):
        publish(publication)
    assert not (output / 'publication.json').exists()
    assert 'publication.json' not in drive.uploads


def test_resume_rejects_changed_inventory(publication):
    drive, manifest, source, _ = publication
    drive.fail_name = 'table.tsv'
    with pytest.raises(OSError):
        publish(publication)
    (source / 'new.txt').write_text('new')
    manifest['outputs']['files'] = inventory(source)
    with pytest.raises(ManifestError, match='differ from the saved plan'):
        publish(publication, resume=True)


def test_nonempty_directory_and_conversion_rejected_before_network(publication):
    drive, manifest, _, output = publication
    output.mkdir()
    (output / '.hidden').touch()
    with pytest.raises(ManifestError, match='empty'):
        publish(publication)
    assert drive.counter == 0
    manifest['conversion_requested'] = True
    with pytest.raises(ManifestError, match='convert'):
        publish(publication)
    assert drive.counter == 0


def test_parent_access_failure_leaves_resume_record(publication):
    drive, _, _, output = publication
    drive.items['parent']['capabilities']['canAddChildren'] = False
    with pytest.raises(ManifestError, match='permit adding'):
        publish(publication)
    assert (output / 'upload-state.json').exists()
    assert not drive.uploads


def test_remote_tamper_detected_on_completed_resume(publication):
    drive, _, _, _ = publication
    result = publish(publication)
    record = result['manifest']['outputs']['files'][0]
    drive.bytes[record['file_id']] = b'tampered'
    with pytest.raises(ManifestError, match='verification failed'):
        publish(publication, resume=True)


@pytest.mark.parametrize('value', ['folder-ID', 'https://drive.google.com/drive/u/0/folders/folder-ID?usp=sharing'])
def test_folder_argument(value):
    assert folder_id(value) == 'folder-ID'


@pytest.mark.parametrize('value', ['', 'a/b', 'https://evil.test/folders/id', 'https://drive.google.com/file/d/id'])
def test_invalid_folder_argument(value):
    with pytest.raises(ManifestError):
        folder_id(value)


def test_transport_checksum_metadata_and_fallback(monkeypatch):
    service = Mock()
    drive = DriveTransport(service)
    monkeypatch.setattr(drive, 'metadata', lambda _: {'sha256Checksum': 'a' * 64})
    assert drive.remote_sha256('id') == 'a' * 64
    service.files.assert_not_called()
    monkeypatch.setattr(drive, 'metadata', lambda _: {'id': 'id'})
    class Download:
        def __init__(self, writer, request, chunksize):
            self.writer = writer
        def next_chunk(self, num_retries):
            self.writer.write(b'actual downloaded bytes')
            return None, True
    monkeypatch.setattr('deportation.drive_transport.MediaIoBaseDownload', Download)
    assert drive.remote_sha256('id') == hashlib.sha256(b'actual downloaded bytes').hexdigest()


def test_transport_folder_readback_validation():
    service = Mock()
    service.files.return_value.get.return_value.execute.return_value = {
        'id': 'id', 'name': 'wrong-name', 'parents': ['parent'], 'mimeType': FOLDER_MIME}
    with pytest.raises(ManifestError, match='folder changed'):
        DriveTransport(service).ensure_folder('id', 'name', 'parent')


def test_upload_using_official_client_http_contract(tmp_path):
    from googleapiclient.discovery import build
    from googleapiclient.http import HttpMockSequence
    source = tmp_path / 'file.tsv'
    source.write_bytes(b'id\n001\n')
    http = HttpMockSequence([
        ({'status': '404', 'content-type': 'application/json'}, b'{"error":{"code":404,"message":"missing"}}'),
        ({'status': '200', 'location': 'https://www.googleapis.com/upload/drive/v3/files?upload_id=test'}, b''),
        ({'status': '200', 'content-type': 'application/json'}, b'{"id":"preallocated-id"}'),
    ])
    service = build('drive', 'v3', http=http, static_discovery=True, cache_discovery=False)
    DriveTransport(service).upload(source, 'preallocated-id', 'file.tsv', 'parent')
    assert len(http._iterable) == 0


def test_manifest_upload_lost_response_resume(publication):
    drive, _, _, output = publication
    drive.fail_name = 'publication.json'
    with pytest.raises(OSError):
        publish(publication)
    assert not json.loads((output / 'upload-state.json').read_text()).get('complete')
    drive.fail_name = None
    result = publish(publication, resume=True)
    assert drive.uploads.count('publication.json') == 1
    assert load_manifest(output / 'publication.json') == result['manifest']


def test_auth_uses_pkce_and_private_token(monkeypatch, tmp_path):
    from deportation.drive_transport import authenticate
    flow = Mock()
    flow.run_local_server.return_value.to_json.return_value = '{"refresh_token":"test-token"}'
    factory = Mock(return_value=flow)
    monkeypatch.setattr('deportation.drive_transport.InstalledAppFlow.from_client_secrets_file', factory)
    token = tmp_path / 'private' / 'token.json'
    authenticate(tmp_path / 'client.json', token)
    assert factory.call_args.kwargs['autogenerate_code_verifier'] is True
    assert flow.run_local_server.call_args.kwargs['host'] == '127.0.0.1'
    assert token.stat().st_mode & 0o077 == 0


def test_missing_token_explains_login(tmp_path):
    with pytest.raises(ManifestError, match='publish-auth'):
        DriveTransport.from_token(tmp_path / 'missing.json')


def test_published_validation_requires_completion_fields(publication):
    from deportation.publication import validate_manifest
    drive, _, _, _ = publication
    manifest = publish(publication)['manifest']
    del manifest['outputs']['files'][0]['file_id']
    with pytest.raises(ManifestError, match='remote folder and file IDs'):
        validate_manifest(manifest)
    manifest['outputs']['files'][0]['file_id'] = 'test-id'
    manifest['publication']['reproducible'] = True
    with pytest.raises(ManifestError, match='full reproduction'):
        validate_manifest(manifest)


def test_publish_cli_routes_and_returns_valid_result(publication, monkeypatch, capsys):
    import sys
    from deportation.publication import main
    drive, manifest, source, output = publication
    monkeypatch.setattr('deportation.publication.build_manifest', lambda *args, **kwargs: manifest)
    monkeypatch.setattr(DriveTransport, 'from_token', lambda *args, **kwargs: drive)
    monkeypatch.setattr(sys, 'argv', ['deportation-publish', 'publish', str(source),
                                    '--output-dir', str(output), '--drive-parent', 'parent',
                                    '--folder-name', 'Release'])
    main()
    result = json.loads(capsys.readouterr().out)
    assert result['manifest']['state'] == 'published'
    path = output / 'result.json'
    path.write_text(json.dumps(result))
    assert validate_document(path)['input'] == 'publication result'
