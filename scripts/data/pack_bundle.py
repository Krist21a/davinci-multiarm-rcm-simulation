"""Pack one raw-data manifest bundle into a hashed zip archive."""
import argparse
import hashlib
import os
from pathlib import Path
import zipfile

from raw_manifest_common import load_manifest, selected_entries, sha256_file, verify_entries

ROOT = Path(__file__).resolve().parents[2]


def sha256_stream(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b''):
        digest.update(chunk)
    return digest.hexdigest()


def is_inside(path, root):
    try:
        Path(path).resolve().relative_to(Path(root).resolve())
        return True
    except ValueError:
        return False


def pack(manifest_path, bundle, out_dir, root=ROOT):
    root = Path(root).resolve()
    out_dir = Path(out_dir).resolve()
    if is_inside(out_dir, root):
        raise ValueError(f'output directory must be outside the repository: {out_dir}')
    manifest = load_manifest(manifest_path)
    entries = selected_entries(manifest, [bundle])
    if not entries:
        raise ValueError(f'unknown or empty bundle: {bundle}')
    verification = verify_entries(entries, root)
    missing = sum(item['missing'] for item in verification.values())
    mismatched = sum(item['mismatched'] for item in verification.values())
    if missing or mismatched:
        raise ValueError(f'bundle is not intact before packing: missing={missing} mismatched={mismatched}')

    zip_path = out_dir / f'{bundle}-v1.zip'
    sha_path = out_dir / f'{bundle}-v1.zip.sha256'
    tmp_path = out_dir / f'.{bundle}-v1.zip.tmp'
    for path in (zip_path, sha_path, tmp_path):
        if path.exists():
            raise FileExistsError(f'output already exists: {path}')
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(tmp_path, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
            for rel in sorted(entries):
                archive.write(root / rel, rel)
        with zipfile.ZipFile(tmp_path) as archive:
            names = sorted(archive.namelist())
            if names != sorted(entries):
                raise ValueError('zip member set differs from the manifest bundle')
            for rel in names:
                with archive.open(rel) as member:
                    actual = sha256_stream(member)
                if actual != entries[rel]['sha256']:
                    raise ValueError(f'zip member hash mismatch: {rel}')
        tmp_path.rename(zip_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    archive_sha = sha256_file(zip_path)
    sha_path.write_text(f'{archive_sha}  {zip_path.name}\n', encoding='utf-8', newline='\n')
    return {
        'bundle': bundle,
        'files': len(entries),
        'bytes': sum(int(entry['bytes']) for entry in entries.values()),
        'zip': str(zip_path),
        'zip_bytes': zip_path.stat().st_size,
        'zip_sha256': archive_sha,
        'sha_file': str(sha_path),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--bundle', required=True)
    parser.add_argument('--out-dir', required=True)
    args = parser.parse_args(argv)
    try:
        result = pack(args.manifest, args.bundle, args.out_dir)
    except (ValueError, FileExistsError) as exc:
        parser.exit(1, f'pack failed: {exc}\n')
    print('pack: {files} files, {bytes} bytes -> {zip} ({zip_bytes} bytes) sha256 {zip_sha256}'.format(**result))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
