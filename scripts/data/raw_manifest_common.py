"""Shared helpers for the raw data release manifest tools."""
import hashlib
import json
from pathlib import Path


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def posix_path(path):
    return Path(path).as_posix()


def assign_bundle(path, offline_paths):
    path = path.replace('\\', '/')
    parts = path.split('/')
    if path in offline_paths:
        return 'offline-regression'
    if path.startswith('validation/task/m7_marked_hinge_v1/'):
        return 'm7-marked-replay'
    if path.startswith('validation/task/m5_v4_hinge_closed_loop_v3/'):
        return 'marked-m5v4-m6'
    if len(parts) > 2 and parts[0] == 'validation' and parts[1] == 'task' and parts[2].startswith('m6_'):
        return 'marked-m5v4-m6'
    return 'validation-archive'


def selected_entries(manifest, bundles=None):
    files = manifest.get('files', {})
    if not bundles:
        return dict(files)
    wanted = set(bundles)
    return {path: entry for path, entry in files.items() if entry.get('bundle') in wanted}


def verify_entries(entries, root):
    root = Path(root)
    bundles = {}
    for rel, entry in sorted(entries.items()):
        bundle = entry['bundle']
        report = bundles.setdefault(bundle, {
            'files': 0,
            'bytes': 0,
            'present': 0,
            'missing': 0,
            'mismatched': 0,
            'missing_paths': [],
            'mismatched_paths': [],
        })
        report['files'] += 1
        report['bytes'] += int(entry.get('bytes', 0))
        path = root / rel
        if not path.is_file():
            report['missing'] += 1
            report['missing_paths'].append(rel)
            continue
        if sha256_file(path) != entry['sha256']:
            report['mismatched'] += 1
            report['mismatched_paths'].append(rel)
            continue
        report['present'] += 1
    return bundles


def verify_manifest(manifest, root, bundles=None):
    entries = selected_entries(manifest, bundles)
    report = verify_entries(entries, root)
    missing = sum(item['missing'] for item in report.values())
    mismatched = sum(item['mismatched'] for item in report.values())
    return {
        'manifest': manifest.get('schema'),
        'root': str(Path(root)),
        'bundles': report,
        'missing': missing,
        'mismatched': mismatched,
    }


def strip_detail_paths(report, keep=20):
    # Keep machine-readable evidence bounded in normal command output while preserving counts.
    import copy
    result = copy.deepcopy(report)
    for bundle in result.get('bundles', {}).values():
        for key in ('missing_paths', 'mismatched_paths'):
            paths = bundle.get(key, [])
            if len(paths) > keep:
                bundle[key] = paths[:keep] + ['...']
    return result
