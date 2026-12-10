"""Portable verification and temporary Windows mapping for frozen external artifacts."""
from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import hashlib
import json
import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / 'config' / 'data' / 'offline_regression_data_v1.json'
FROZEN_ROOT = Path('F:/davinci_m5_learn')
FROZEN_PREFIX = 'F:/davinci_m5_learn/'
ERROR_FILE_NOT_FOUND = 2
_KERNEL32 = None


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def split_external_path(path):
    text = str(path).replace('\\', '/')
    if not text.lower().startswith(FROZEN_PREFIX.lower()):
        raise ValueError(f'external artifact has an unexpected prefix: {path}')
    relative = text[len(FROZEN_PREFIX):]
    parts = relative.split('/')
    if (not relative or any(part in ('', '.', '..') for part in parts)
            or ':' in relative):
        raise ValueError(f'external artifact path is empty or contains traversal: {path}')
    return '/'.join(parts)


def external_pins(manifest):
    """Return deduplicated frozen relative paths and pins from a manifest dictionary."""
    pins = {}
    canonical = {}

    def entries():
        for spec in manifest.get('modules', {}).values():
            yield from spec.get('external_files', {}).items()
        for spec in manifest.get('tests', {}).values():
            yield from spec.get('external_files', {}).items()

    for path, sha256 in entries():
        relative = split_external_path(path)
        if not isinstance(sha256, str) or len(sha256) != 64 or any(
                char not in '0123456789abcdefABCDEF' for char in sha256):
            raise ValueError(f'invalid external artifact sha256 for {path}')
        sha256 = sha256.lower()
        key = relative.lower()
        if key in pins and pins[key][1] != sha256:
            raise ValueError(f'conflicting external artifact pins for {relative}')
        if key not in pins:
            pins[key] = (relative, sha256)
            canonical[relative] = sha256
    if not pins:
        raise ValueError('manifest contains no external artifact pins')
    return {relative: canonical[relative] for relative in sorted(canonical)}


def load_external_pins(manifest_path=MANIFEST):
    manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    return external_pins(manifest)


def check_external(root, manifest_path=MANIFEST):
    """Hash-check every pinned artifact below a directory corresponding to F:/davinci_m5_learn."""
    root = Path(root)
    pins = load_external_pins(manifest_path)
    files = {}
    missing = []
    mismatched = []
    matched = 0
    checked = 0
    for relative, expected in sorted(pins.items()):
        target = root.joinpath(*relative.split('/'))
        detail = {
            'path': str(target),
            'expected_sha256': expected,
            'actual_sha256': None,
            'status': 'missing',
        }
        if target.is_file():
            actual = sha256_file(target)
            checked += 1
            detail['actual_sha256'] = actual
            if actual == expected:
                detail['status'] = 'ok'
                matched += 1
            else:
                detail['status'] = 'mismatched'
                mismatched.append(relative)
        else:
            missing.append(relative)
        files[relative] = detail
    return {
        'root': str(root.resolve()),
        'expected': len(pins),
        'checked': checked,
        'matched': matched,
        'missing': missing,
        'mismatched': mismatched,
        'complete': not missing and not mismatched,
        'files': files,
    }


def verify_precondition(root):
    root = Path(root)
    if not root.is_dir():
        raise ValueError(f'external artifact root is not a directory: {root}')
    result = check_external(root)
    if not result['complete']:
        raise ValueError(
            'external artifact copy is incomplete or mismatched: '
            f"missing={len(result['missing'])} mismatched={len(result['mismatched'])}")
    return result


def samefile_if_present(left, right):
    try:
        return Path(left).samefile(Path(right))
    except (FileNotFoundError, OSError):
        return False


def kernel32():
    global _KERNEL32
    if os.name != 'nt':
        raise RuntimeError('QueryDosDeviceW is only available on Windows')
    if _KERNEL32 is None:
        _KERNEL32 = ctypes.WinDLL('kernel32', use_last_error=True)
        _KERNEL32.QueryDosDeviceW.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD]
        _KERNEL32.QueryDosDeviceW.restype = wintypes.DWORD
        _KERNEL32.DefineDosDeviceW.argtypes = [wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR]
        _KERNEL32.DefineDosDeviceW.restype = wintypes.BOOL
    return _KERNEL32


def query_dos_device(device):
    """Return the exact NT target for a DOS device, None if absent, or raise for unexpected errors."""
    buffer = ctypes.create_unicode_buffer(32768)
    length = kernel32().QueryDosDeviceW(device, buffer, len(buffer))
    if length:
        return buffer.value
    error = ctypes.get_last_error()
    if error == ERROR_FILE_NOT_FOUND:
        return None
    raise RuntimeError(f'QueryDosDeviceW({device}) failed with Windows error {error}')


def drive_letter_reserved(device):
    return query_dos_device(device) is not None


def decode_device_target(target):
    text = target.rstrip('\x00')
    if text.startswith('\\??\\'):
        text = text[4:]
    if text.upper().startswith('UNC\\'):
        text = '\\\\' + text[4:]
    return os.path.normcase(os.path.normpath(text))


def raw_device_target_matches(raw_target, expected_directory):
    expected = os.path.normcase(os.path.normpath(str(Path(expected_directory).resolve())))
    return decode_device_target(raw_target) == expected


def device_target_matches(device, expected_directory):
    target = query_dos_device(device)
    if target is None:
        return False
    return raw_device_target_matches(target, expected_directory)


def create_subst(device, target):
    try:
        subprocess.run(['subst', device, str(target)], check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or str(exc)).strip()
        raise RuntimeError(f'subst {device} failed: {detail}') from exc


def remove_dos_device_exact(device, raw_target):
    flags = 0x1 | 0x2 | 0x4  # RAW_TARGET_PATH | REMOVE_DEFINITION | EXACT_MATCH_ON_REMOVE
    if not kernel32().DefineDosDeviceW(flags, device, raw_target):
        error = ctypes.get_last_error()
        raise RuntimeError(f'DefineDosDeviceW({device}) exact removal failed with Windows error {error}')


@contextmanager
def mapped_external_root(root):
    """Yield with a verified copy visible at F:/davinci_m5_learn when a temporary subst is needed."""
    if root is None:
        yield
        return
    root = Path(root)
    verify_precondition(root)
    if os.name != 'nt':
        raise ValueError('temporary external-root mapping is supported only on Windows')
    if samefile_if_present(root, FROZEN_ROOT):
        yield
        return

    device = 'F:'
    if drive_letter_reserved(device):
        raise ValueError('F: is occupied by another device or mapping; no drive was changed')
    root = root.resolve()
    if root.name.lower() != 'davinci_m5_learn':
        raise ValueError("an external artifact copy must be named 'davinci_m5_learn' for frozen execution")

    parent = root.parent
    create_subst(device, parent)
    try:
        if not samefile_if_present(root, FROZEN_ROOT):
            raise ValueError('temporary F: mapping does not resolve to the verified external artifact copy')
        yield
    finally:
        try:
            raw_target = query_dos_device(device)
            if raw_target is None or not raw_device_target_matches(raw_target, parent):
                raise RuntimeError('temporary F: mapping is absent or no longer owned by this process')
            remove_dos_device_exact(device, raw_target)
        except Exception as exc:
            raise RuntimeError(
                'failed to clean up the temporary F: mapping; no unrelated drive was removed: '
                f'{exc}') from exc
