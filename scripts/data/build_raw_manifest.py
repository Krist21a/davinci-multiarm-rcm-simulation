"""Build the hashed manifest for raw validation data kept out of Git."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from raw_manifest_common import assign_bundle, sha256_file

ROOT = Path(__file__).resolve().parents[2]
CHUNK_SIZE = 1024 * 1024


def git_paths(root, *args):
    output = subprocess.check_output(['git', 'ls-files', '-z', *args], cwd=root)
    return [item.decode('utf-8') for item in output.split(b'\0') if item]


def ignored_validation_files(root):
    return git_paths(root, '--others', '--ignored', '--exclude-standard', '--', 'validation')


def large_untracked_task_jsons(root):
    paths = git_paths(root, '--others', '--exclude-standard', '--', 'validation/task')
    return [
        path for path in paths
        if path.endswith('.json') and (root / path).is_file() and (root / path).stat().st_size > CHUNK_SIZE
    ]


def offline_expected(root):
    path = root / 'config/data/offline_regression_data_v1.json'
    data = json.loads(path.read_text(encoding='utf-8'))
    expected = {}
    for test in data.get('tests', {}).values():
        expected.update(test.get('files', {}))
    return expected


def excluded(path):
    return (
        path.startswith('validation/anatomy/') or
        path.startswith('validation/build/') or
        '__pycache__/' in path or
        path.endswith('.pyc')
    )


def collect_paths(root):
    paths = set(path for path in ignored_validation_files(root) if not excluded(path))
    paths.update(path for path in large_untracked_task_jsons(root) if not excluded(path))
    return sorted(paths)


def cross_check(files, root):
    offline = offline_expected(root)
    replay_path = root / 'validation/task/m7_marked_hinge_v1/replay_files.json'
    replay = json.loads(replay_path.read_text(encoding='utf-8'))
    replay_files = replay.get('files', {})
    mismatches = []
    absent_offline = []
    for path, expected in sorted(offline.items()):
        actual = files.get(path, {}).get('sha256')
        if actual is None:
            absent_offline.append(path)
        elif actual != expected:
            mismatches.append({'path': path, 'source': 'offline_regression_data_v1', 'expected': expected, 'actual': actual})
    m7_prefix = 'validation/task/m7_marked_hinge_v1/'
    m7_present = sorted(path for path in files if path.startswith(m7_prefix))
    present_set = set(m7_present)
    replay_set = {path for path in replay_files if path.startswith(m7_prefix)}
    for path in sorted(present_set & replay_set):
        actual = files[path]['sha256']
        expected = replay_files[path]
        if actual != expected:
            mismatches.append({'path': path, 'source': 'm7_replay_files', 'expected': expected, 'actual': actual})
    result = {
        'offline_regression': {
            'expected_files': len(offline),
            'present_files': len(offline) - len(absent_offline),
            'absent_files': len(absent_offline),
            'absent_paths': absent_offline,
            'hash_mismatches': sum(1 for item in mismatches if item['source'] == 'offline_regression_data_v1'),
        },
        'm7_replay_files': {
            'm7_files_present': len(m7_present),
            'replay_entries': len(replay_files),
            'm7_files_absent_from_replay': len(present_set - replay_set),
            'replay_entries_absent_from_manifest': len(replay_set - present_set),
            'm7_paths_absent_from_replay': sorted(present_set - replay_set),
            'replay_paths_absent_from_manifest': sorted(replay_set - present_set),
            'hash_mismatches': sum(1 for item in mismatches if item['source'] == 'm7_replay_files'),
        },
        'hash_mismatches': mismatches,
    }
    return result


def build(root):
    root = Path(root)
    paths = collect_paths(root)
    offline_paths = set(offline_expected(root))
    files = {}
    for index, rel in enumerate(paths, 1):
        file_path = root / rel
        files[rel] = {
            'bytes': file_path.stat().st_size,
            'sha256': sha256_file(file_path),
            'bundle': assign_bundle(rel, offline_paths),
        }
        if index % 500 == 0:
            print(f'hashed {index}/{len(paths)}', flush=True)
    bundle_order = ('offline-regression', 'm7-marked-replay', 'marked-m5v4-m6', 'validation-archive')
    descriptions = {
        'offline-regression': 'Raw files required by the two data-bound offline regression tests.',
        'm7-marked-replay': 'Raw RGB-D replay files for the M7 marked-hinge paired evaluation.',
        'marked-m5v4-m6': 'Raw RGB-D replay files for the M5-v4 closed-loop and M6 marked-arm studies.',
        'validation-archive': 'Other validation raw captures, logs, frames, and large uncited JSON records kept out of Git.',
    }
    bundles = {}
    for name in bundle_order:
        entries = [entry for entry in files.values() if entry['bundle'] == name]
        bundles[name] = {
            'description': descriptions[name],
            'files': len(entries),
            'bytes': sum(int(entry['bytes']) for entry in entries),
        }
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
    manifest = {
        'schema': 'raw_data_manifest_v1',
        'generated_from_commit': head,
        'scope': 'Git-ignored raw files under validation/ plus large uncited JSONs; external F:/davinci_m5_learn data is inventoried separately and not hashed here.',
        'bundles': bundles,
        'files': files,
    }
    manifest['cross_checks'] = cross_check(files, root)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, help='manifest output path; must not already exist')
    args = parser.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        parser.error(f'output already exists: {out}')
    manifest = build(ROOT)
    checks = manifest['cross_checks']
    print(json.dumps({
        'offline_regression': checks['offline_regression'],
        'm7_replay_files': {key: value for key, value in checks['m7_replay_files'].items() if not key.endswith('paths')},
    }, indent=2, sort_keys=True), flush=True)
    if checks['hash_mismatches']:
        print('hash mismatch cross-check failed; manifest not written', file=sys.stderr)
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(manifest, ensure_ascii=False, indent=1, sort_keys=True) + '\n'
    out.write_bytes(text.encode('utf-8').replace(b'\r\n', b'\n'))
    print(f'wrote {out} ({len(manifest["files"])} files)', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
