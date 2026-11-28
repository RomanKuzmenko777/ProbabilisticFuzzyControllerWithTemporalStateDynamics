"""Check retained inputs against their original pre-cleanup SHA-256 hashes."""
import gzip
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from repro.storage import digest, read_json, safe_path, write_json


def main():
    originals = read_json(ROOT / 'provenance/retained_original_files.json')
    compressed = {r['path']: r for r in read_json(ROOT / 'integrity/compressed_data.json')}
    for item in originals:
        relative = item['path']
        if relative in compressed:
            h = hashlib.sha256()
            size = 0
            with gzip.open(safe_path(compressed[relative]['archive']), 'rb') as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    size += len(block)
                    h.update(block)
            actual = h.hexdigest()
        else:
            path = safe_path(relative)
            actual, size = digest(path), path.stat().st_size
        if actual != item['sha256'] or size != item['bytes']:
            raise ValueError('Original bytes changed: ' + relative)
    manifest = read_json(ROOT / 'source_materials/manifest.json')
    with zipfile.ZipFile(ROOT / 'provenance/VirtualActuator.snapshot.zip') as archive:
        for item in manifest['repository']['tracked_files']:
            name = str(Path(item['path']).relative_to('source_materials/VirtualActuator')).replace('\\', '/')
            data = archive.read(name)
            if hashlib.sha256(data).hexdigest() != item['sha256'] or len(data) != item['size_bytes']:
                raise ValueError('Original upstream snapshot bytes changed: ' + name)
    result = {'all_retained_original_bytes_match': True, 'retained_inputs_checked': len(originals),
              'unchanged_kernel_files': sum(r['path'].startswith('src/') for r in originals),
              'upstream_snapshot_files_checked': len(manifest['repository']['tracked_files']),
              'declared_non_numerical_changes': read_json(ROOT / 'provenance/publication_changes.json')}
    write_json(ROOT / 'runs/original_bytes/report.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
