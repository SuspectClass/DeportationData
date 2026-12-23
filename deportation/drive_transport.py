"""Terminal Google Drive access using the official client libraries."""
from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import tempfile
import re
from contextlib import redirect_stdout
import sys
from pathlib import Path
from urllib.parse import urlparse

from google.auth.exceptions import GoogleAuthError
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaFileUpload, MediaIoBaseDownload

from .publication import ManifestError

SCOPES = ['https://www.googleapis.com/auth/drive']
DEFAULT_TOKEN = Path.home() / '.config' / 'deportation' / 'drive-token.json'
FOLDER_MIME = 'application/vnd.google-apps.folder'
FIELDS = 'id,name,mimeType,parents,size,sha256Checksum,trashed,webViewLink,capabilities(canAddChildren)'


def folder_id(value: str) -> str:
    if value.startswith('https://'):
        parsed = urlparse(value)
        if parsed.hostname != 'drive.google.com':
            raise ManifestError('Expected a drive.google.com folder URL')
        match = re.search(r'/folders/([A-Za-z0-9_-]+)', parsed.path)
        if not match:
            raise ManifestError('Expected a Drive /folders/ URL')
        value = match.group(1)
    if not re.fullmatch(r'[A-Za-z0-9_-]+', value):
        raise ManifestError('Invalid Drive folder ID')
    return value


def atomic_json(path: Path, value: dict) -> None:
    """Private atomic state writes (also used for OAuth refresh tokens)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f'.{path.name}-', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def authenticate(client_secrets: Path, token_path: Path = DEFAULT_TOKEN) -> None:
    """Explicit browser login; never invoked implicitly by a dry run."""
    flow = InstalledAppFlow.from_client_secrets_file(
        str(client_secrets.expanduser()), SCOPES, autogenerate_code_verifier=True)
    with redirect_stdout(sys.stderr):
        credentials = flow.run_local_server(host='127.0.0.1', port=0, timeout_seconds=300)
    atomic_json(token_path.expanduser(), json.loads(credentials.to_json()))


class DriveTransport:
    def __init__(self, service):
        self.service = service

    @classmethod
    def from_token(cls, path: Path = DEFAULT_TOKEN):
        path = path.expanduser()
        if not path.is_file():
            raise ManifestError('Drive login is required: run poe publish-auth --client-secrets CLIENT.json')
        try:
            credentials = Credentials.from_authorized_user_file(str(path), SCOPES)
            if not credentials.valid:
                if not credentials.refresh_token:
                    raise ManifestError('Drive credentials have expired; run poe publish-auth again')
                credentials.refresh(Request())
                atomic_json(path, json.loads(credentials.to_json()))
            return cls(build('drive', 'v3', credentials=credentials, cache_discovery=False))
        except GoogleAuthError as error:
            raise ManifestError('Drive authentication failed; run poe publish-auth again') from error

    def new_id(self) -> str:
        return str(self.service.files().generateIds(count=1, space='drive', type='files')
                   .execute(num_retries=3)['ids'][0])

    def metadata(self, file_id: str) -> dict | None:
        try:
            return dict(self.service.files().get(fileId=file_id, fields=FIELDS,
                                                supportsAllDrives=True).execute(num_retries=3))
        except HttpError as error:
            if error.resp.status == 404:
                return None
            raise

    def ensure_folder(self, file_id: str, name: str, parent_id: str) -> dict:
        existing = self.metadata(file_id)
        if existing is None:
            self.service.files().create(
                body={'id': file_id, 'name': name, 'mimeType': FOLDER_MIME, 'parents': [parent_id]},
                fields=FIELDS, supportsAllDrives=True).execute(num_retries=3)
            existing = self.metadata(file_id)
        if (not existing or existing.get('trashed') or existing.get('mimeType') != FOLDER_MIME
                or existing.get('name') != name or parent_id not in existing.get('parents', [])):
            raise ManifestError(f'Remote folder changed or could not be verified: {name}')
        return existing

    def list_children(self, folder_id: str) -> list[dict]:
        records: list[dict] = []
        page_token = None
        while True:
            response = self.service.files().list(
                q=f"'{folder_id}' in parents and trashed = false", pageSize=1000,
                pageToken=page_token, fields=f'nextPageToken,files({FIELDS})',
                supportsAllDrives=True, includeItemsFromAllDrives=True).execute(num_retries=3)
            records.extend(dict(item) for item in response.get('files', []))
            page_token = response.get('nextPageToken')
            if not page_token:
                return records

    def upload(self, path: Path, file_id: str, name: str, parent_id: str,
               *, update: bool = False) -> None:
        # A generated ID is journaled before create. A lost final response is
        # recovered by reading that ID, rather than creating a same-name copy.
        existing = self.metadata(file_id)
        if existing is not None and not update:
            return
        if update and not existing:
            raise ManifestError(f'Remote file disappeared before update: {name}')
        media = MediaFileUpload(str(path), mimetype=mimetypes.guess_type(name)[0]
                                or 'application/octet-stream', chunksize=8 * 1024 * 1024, resumable=True)
        try:
            if update:
                request = self.service.files().update(
                    fileId=file_id, media_body=media, fields='id', supportsAllDrives=True)
            else:
                request = self.service.files().create(
                    body={'id': file_id, 'name': name, 'parents': [parent_id]}, media_body=media,
                    fields='id', supportsAllDrives=True)
            result = None
            while result is None:
                _, result = request.next_chunk(num_retries=3)
        finally:
            media.stream().close()

    def remote_sha256(self, file_id: str) -> str:
        metadata = self.metadata(file_id)
        if not metadata or metadata.get('trashed'):
            raise ManifestError(f'Remote file is unavailable: {file_id}')
        if metadata.get('sha256Checksum'):
            return str(metadata['sha256Checksum'])

        class HashWriter:
            def __init__(self) -> None:
                self.digest = hashlib.sha256()

            def write(self, block):
                self.digest.update(block)
                return len(block)

        writer = HashWriter()
        downloader = MediaIoBaseDownload(writer, self.service.files().get_media(
            fileId=file_id, supportsAllDrives=True), chunksize=8 * 1024 * 1024)
        done = False
        while not done:
            _, done = downloader.next_chunk(num_retries=3)
        return writer.digest.hexdigest()
