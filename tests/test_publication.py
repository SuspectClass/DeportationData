"""Publication contract tests without Drive access."""
import copy
import json
import subprocess

import pytest

from deportation.publication import ManifestError, build_manifest, export_plan, git_source, inventory, load_manifest, validate_manifest


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / 'repo'
    root.mkdir()
    def git(*args):
        return subprocess.check_output(['git', '-C', str(root), *args], stderr=subprocess.PIPE)
    git('init')
    git('config', 'user.email', 'test@example.org')
    git('config', 'user.name', 'Test')
    (root / 'source.py').write_text('print(1)\n')
    git('add', '.')
    git('commit', '-m', 'fixture')
    return root, git


@pytest.fixture
def manifest(repo, tmp_path):
    outputs = tmp_path / 'outputs'
    outputs.mkdir()
    (outputs / 'table.tsv').write_text('id\n001\n')
    return build_manifest(repo[0], outputs, output_folder_id='destination', convert=True)


def test_clean_source(manifest, repo):
    assert manifest['source']['git_commit'] == repo[1]('rev-parse', 'HEAD').decode().strip()
    assert not manifest['source']['dirty']
    assert validate_manifest(manifest) == manifest
    assert manifest['outputs']['files'][0]['size_bytes'] == 7
    assert not export_plan(manifest)['remote_checked']


@pytest.mark.parametrize('change', ['untracked', 'unstaged', 'staged'])
def test_dirty_requires_override(repo, change):
    root, git = repo
    (root / ('new.txt' if change == 'untracked' else 'source.py')).write_text('changed')
    if change == 'staged':
        git('add', '.')
    with pytest.raises(ManifestError, match='--allow-dirty'):
        git_source(root)
    assert git_source(root, allow_dirty=True)['dirty']


@pytest.mark.parametrize('path', ['../escape', '/absolute', 'a/../b', 'a//b', './a', 'C:/x', 'a\\b', '.'])
def test_unsafe_paths(manifest, path):
    manifest['outputs']['files'][0]['path'] = path
    with pytest.raises(ManifestError):
        validate_manifest(manifest)


@pytest.mark.parametrize('mutation', ['version', 'hash', 'size', 'duplicate', 'unknown', 'dirty'])
def test_invalid_contract(manifest, mutation):
    entry = manifest['outputs']['files'][0]
    if mutation == 'version':
        manifest['schema_version'] = True
    elif mutation == 'hash':
        entry['sha256'] = 'invalid'
    elif mutation == 'size':
        entry['size_bytes'] = True
    elif mutation == 'duplicate':
        manifest['outputs']['files'].append(dict(entry))
    elif mutation == 'unknown':
        manifest['unexpected'] = True
    else:
        manifest['source']['dirty'] = True
    with pytest.raises(ManifestError):
        validate_manifest(manifest)


def test_incremental(manifest):
    previous = copy.deepcopy(manifest)
    previous['outputs']['files'].append({'path': 'old.txt', 'size_bytes': 0, 'sha256': '0' * 64})
    assert [a['action'] for a in export_plan(manifest, previous)['actions']] == ['skip', 'convert', 'preserve']
    manifest['outputs']['files'][0]['sha256'] = '1' * 64
    assert export_plan(manifest, previous)['actions'][0]['action'] == 'update'
    manifest['outputs']['folder_id'] = 'different'
    with pytest.raises(ManifestError):
        export_plan(manifest, previous)


def test_inventory(tmp_path):
    (tmp_path / 'z').write_text('last')
    (tmp_path / 'a').write_text('first')
    assert [i['path'] for i in inventory(tmp_path)] == ['a', 'z']
    (tmp_path / 'link').symlink_to(tmp_path / 'a')
    with pytest.raises(ManifestError):
        inventory(tmp_path)


def test_json(manifest, tmp_path):
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps(manifest))
    assert load_manifest(path) == manifest
    path.write_text('{"schema_version": 1, "schema_version": 2}')
    with pytest.raises(ManifestError, match='Duplicate JSON key'):
        load_manifest(path)


def test_save_manifest_creates_directory_and_refuses_reuse(manifest, tmp_path):
    from deportation.publication import save_manifest
    directory = tmp_path / 'new' / 'publication'
    path = save_manifest(manifest, directory)
    assert path.name == 'publication.json'
    assert load_manifest(path) == manifest
    before = path.read_bytes()
    with pytest.raises(ManifestError, match='empty'):
        save_manifest(manifest, directory)
    assert path.read_bytes() == before


def test_save_manifest_refuses_hidden_files(manifest, tmp_path):
    from deportation.publication import save_manifest
    (tmp_path / '.hidden').touch()
    with pytest.raises(ManifestError, match='empty'):
        save_manifest(manifest, tmp_path)
    assert not (tmp_path / 'publication.json').exists()


def test_cli_dry_run_writes_nothing(repo, tmp_path):
    import sys
    source = tmp_path / 'exports'
    source.mkdir()
    (source / 'table.tsv').write_text('id\n001\n')
    destination = tmp_path / 'draft'
    command = [sys.executable, '-m', 'deportation.publication', 'publish', str(source),
               '--repo', str(repo[0]), '--dry-run', '--output-dir', str(destination)]
    result = subprocess.run(command, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    validate_manifest(json.loads(result.stdout)['manifest'])
    assert not destination.exists()
    without_destination = subprocess.run(command[:-2], text=True, capture_output=True)
    assert without_destination.returncode == 0, without_destination.stderr
    assert json.loads(without_destination.stdout) == json.loads(result.stdout)
    assert not destination.exists()
    destination.mkdir()
    result = subprocess.run(command, text=True, capture_output=True)
    assert result.returncode == 0
    assert not list(destination.iterdir())
    (destination / '.hidden').write_text('preserve')
    (destination / 'publication.json').write_text('existing manifest')
    result = subprocess.run(command, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert (destination / '.hidden').read_text() == 'preserve'
    assert (destination / 'publication.json').read_text() == 'existing manifest'
    command[-1] = str(source / 'nested')
    result = subprocess.run(command, text=True, capture_output=True)
    assert result.returncode == 2
    assert not (source / 'nested').exists()
    command[-1] = str(tmp_path / 'not-created')
    command.remove('--dry-run')
    result = subprocess.run(command, text=True, capture_output=True)
    assert result.returncode == 2
    assert 'Publishing requires' in result.stderr
    assert not (tmp_path / 'not-created').exists()


@pytest.mark.parametrize('wrapped', [False, True])
def test_validate_document_accepts_manifest_or_plan(manifest, tmp_path, wrapped):
    from deportation.publication import validate_document
    document = export_plan(manifest) if wrapped else manifest
    path = tmp_path / 'document.json'
    path.write_text(json.dumps(document))
    result = validate_document(path)
    assert result['valid']
    assert result['input'] == ('publication plan' if wrapped else 'manifest')
    target = document['manifest'] if wrapped else document
    target['source']['git_commit'] = 'bad'
    path.write_text(json.dumps(document))
    with pytest.raises(ManifestError):
        validate_document(path)


def test_validate_plan_stdin(manifest):
    import sys
    result = subprocess.run([sys.executable, '-m', 'deportation.publication', 'validate', '-'],
                            input=json.dumps(export_plan(manifest)), text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)['input'] == 'publication plan'
