"""Verify files listed in a raw data release manifest without modifying them."""
import argparse
import json
from pathlib import Path

from raw_manifest_common import load_manifest, strip_detail_paths, verify_manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--bundle', action='append', default=None, help='bundle to verify; repeatable; default all')
    parser.add_argument('--root', default='.', help='repository-root-shaped directory containing the files')
    parser.add_argument('--require-complete', action='store_true', help='missing files are a failure')
    args = parser.parse_args(argv)

    manifest = load_manifest(args.manifest)
    known = {entry.get('bundle') for entry in manifest.get('files', {}).values()}
    unknown = sorted(set(args.bundle or []) - known)
    if unknown:
        parser.error('unknown bundle(s): ' + ', '.join(unknown))
    report = verify_manifest(manifest, Path(args.root), args.bundle)
    print(json.dumps(strip_detail_paths(report), ensure_ascii=False, indent=2, sort_keys=True))
    if report['mismatched'] or (args.require_complete and report['missing']):
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
