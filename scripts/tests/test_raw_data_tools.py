import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / 'scripts' / 'data'
if str(DATA_DIR) not in sys.path:
    sys.path.insert(0, str(DATA_DIR))


def load_module(name):
    spec = importlib.util.spec_from_file_location(name, DATA_DIR / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


common = load_module('raw_manifest_common')
verify_tool = load_module('verify_raw_bundle')
pack_tool = load_module('pack_bundle')


def file_entry(path, bundle='test-bundle'):
    data = path.read_bytes()
    import hashlib
    return {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest(), 'bundle': bundle}


class RawDataToolTests(unittest.TestCase):
    def manifest(self, entries):
        return {'schema': 'raw_data_manifest_v1', 'files': entries}

    def test_bundle_assignment_first_match_wins(self):
        rel = 'validation/task/m7_marked_hinge_v1/block/work.npz'
        self.assertEqual(common.assign_bundle(rel, {rel}), 'offline-regression')
        self.assertEqual(common.assign_bundle(rel, set()), 'm7-marked-replay')
        self.assertEqual(common.assign_bundle('validation/task/m6_example/run/work.npz', set()), 'marked-m5v4-m6')
        self.assertEqual(common.assign_bundle('validation/task/other/run/work.npz', set()), 'validation-archive')

    def test_verify_reports_present_missing_and_mismatched(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'good').write_bytes(b'good')
            (root / 'bad').write_bytes(b'wrong')
            entries = {
                'good': file_entry(root / 'good'),
                'missing': {'bytes': 1, 'sha256': '0' * 64, 'bundle': 'test-bundle'},
                'bad': {'bytes': 4, 'sha256': '0' * 64, 'bundle': 'test-bundle'},
            }
            report = common.verify_manifest(self.manifest(entries), root)
            bundle = report['bundles']['test-bundle']
            self.assertEqual((bundle['present'], bundle['missing'], bundle['mismatched']), (1, 1, 1))
            self.assertEqual((report['missing'], report['mismatched']), (1, 1))

    def test_verify_require_complete_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path = root / 'manifest.json'
            entries = {'missing': {'bytes': 1, 'sha256': '0' * 64, 'bundle': 'test-bundle'}}
            manifest_path.write_text(json.dumps(self.manifest(entries)), encoding='utf-8')
            base = ['--manifest', str(manifest_path), '--root', str(root)]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(verify_tool.main(base), 0)
                self.assertEqual(verify_tool.main(base + ['--require-complete']), 1)
            (root / 'missing').write_bytes(b'x')
            entries['missing']['sha256'] = '0' * 64
            manifest_path.write_text(json.dumps(self.manifest(entries)), encoding='utf-8')
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(verify_tool.main(base), 1)

    def test_pack_refuses_output_inside_repository(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / 'repo'
            root.mkdir()
            (root / 'raw').write_bytes(b'raw')
            entries = {'raw': file_entry(root / 'raw')}
            manifest_path = base / 'manifest.json'
            manifest_path.write_text(json.dumps(self.manifest(entries)), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'outside the repository'):
                pack_tool.pack(manifest_path, 'test-bundle', root / 'out', root)

    def test_pack_writes_verified_archive_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / 'repo'
            out = base / 'out'
            root.mkdir()
            (root / 'raw').write_bytes(b'raw')
            entries = {'raw': file_entry(root / 'raw')}
            manifest_path = base / 'manifest.json'
            manifest_path.write_text(json.dumps(self.manifest(entries)), encoding='utf-8')
            result = pack_tool.pack(manifest_path, 'test-bundle', out, root)
            self.assertTrue((out / 'test-bundle-v1.zip').is_file())
            self.assertTrue((out / 'test-bundle-v1.zip.sha256').is_file())
            self.assertEqual(result['files'], 1)
            with self.assertRaises(FileExistsError):
                pack_tool.pack(manifest_path, 'test-bundle', out, root)


if __name__ == '__main__':
    unittest.main()
