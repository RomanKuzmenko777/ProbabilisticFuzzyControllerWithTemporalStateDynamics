"""Integrity checks and offline restoration of byte-identical research inputs."""
import gzip
import hashlib
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def safe_path(relative):
    path = (ROOT / relative).resolve()
    if ROOT not in path.parents:
        raise ValueError('Path is outside the repository: ' + str(relative))
    return path


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def verify_integrity():
    manifest = read_json(ROOT / 'integrity/manifest.json')
    for item in manifest['files']:
        path = safe_path(item['path'])
        if not path.is_file() or digest(path) != item['sha256']:
            raise ValueError('Integrity check failed: ' + item['path'])
    return {'files_checked': len(manifest['files']), 'manifest_sha256': digest(ROOT / 'integrity/manifest.json')}


def open_rows(relative):
    path = safe_path(relative)
    archive = path.with_name(path.name + '.gz')
    # Published compressed bytes are authoritative; local expanded caches are optional.
    stream = gzip.open(archive, 'rt', encoding='utf-8') if archive.is_file() else path.open(encoding='utf-8')
    with stream:
        return [json.loads(line) for line in stream if line.strip()]


def prepare():
    integrity = verify_integrity()
    catalog = read_json(ROOT / 'integrity/compressed_data.json')
    for item in catalog:
        target = safe_path(item['path'])
        archive = safe_path(item['archive'])
        if digest(archive) != item['archive_sha256']:
            raise ValueError('Compressed data changed: ' + item['archive'])
        if target.exists():
            if digest(target) != item['sha256']:
                raise ValueError('Existing expanded data differs; preserved without overwrite: ' + item['path'])
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + '.preparing')
        with gzip.open(archive, 'rb') as source, temporary.open('xb') as dest:
            shutil.copyfileobj(source, dest)
        if temporary.stat().st_size != item['size_bytes'] or digest(temporary) != item['sha256']:
            raise ValueError('Expanded data hash mismatch: ' + item['path'])
        temporary.replace(target)
    manifest = read_json(ROOT / 'source_materials/manifest.json')
    vendor = ROOT / 'source_materials/VirtualActuator'
    expected = {str(Path(item['path']).relative_to('source_materials/VirtualActuator')).replace('\\', '/'): item
                for item in manifest['repository']['tracked_files']}
    with zipfile.ZipFile(ROOT / 'provenance/VirtualActuator.snapshot.zip') as z:
        if set(z.namelist()) != set(expected):
            raise ValueError('Vendor snapshot member list differs from original manifest')
        for relative, item in expected.items():
            data = z.read(relative)
            if hashlib.sha256(data).hexdigest() != item['sha256']:
                raise ValueError('Vendor snapshot byte mismatch: ' + relative)
            path = safe_path(item['path'])
            if path.exists() and digest(path) != item['sha256']:
                raise ValueError('Existing vendor file changed; preserved without overwrite: ' + relative)
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
    git = shutil.which('git')
    if git is None:
        raise RuntimeError('Git is required to restore and authenticate the original source commit')

    def call(*args):
        return subprocess.check_output([git, '-c', 'safe.directory=' + vendor.as_posix(), '-C', str(vendor)]
                                       + list(args), stderr=subprocess.STDOUT, universal_newlines=True).strip()

    if not (vendor / '.git').exists():
        call('init', '--initial-branch=master')
        call('config', 'core.autocrlf', 'true')
        call('config', 'core.filemode', 'false')
        call('remote', 'add', 'origin', manifest['repository']['url'])
        call('fetch', str(ROOT / 'provenance/VirtualActuator.bundle'), 'refs/heads/master')
        call('reset', '--mixed', manifest['repository']['commit'])
    if call('rev-parse', 'HEAD') != manifest['repository']['commit']:
        raise ValueError('Vendor Git commit mismatch')
    if call('remote', 'get-url', 'origin') != manifest['repository']['url'] or call('status', '--porcelain'):
        raise ValueError('Vendor origin/status mismatch')
    return {**integrity, 'expanded_datasets': len(catalog), 'vendor_commit': manifest['repository']['commit'],
            'network_required': False}
