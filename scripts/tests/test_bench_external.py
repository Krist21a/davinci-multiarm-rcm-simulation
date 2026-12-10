"""Unit tests for portable external-artifact verification and bench CLI plumbing."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
from types import SimpleNamespace

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS / 'data'))

import bench
import bench_external


class ExternalPinTests(unittest.TestCase):
    def manifest(self, module_files, test_files=None):
        return {
            'modules': {'module_a': {'external_files': module_files}},
            'tests': {'module_a.Tests.test_example': {'external_files': test_files or {}}},
        }

    def test_deduplicates_module_and_test_pins(self):
        path = 'F:/davinci_m5_learn/item.dll'
        result = bench_external.external_pins(self.manifest({path: 'a' * 64}, {path: 'a' * 64}))
        self.assertEqual(result, {'item.dll': 'a' * 64})

    def test_rejects_empty_pin_set(self):
        with self.assertRaisesRegex(ValueError, 'no external artifact pins'):
            bench_external.external_pins({'modules': {}, 'tests': {}})

    def test_rejects_wrong_prefix_traversal_and_conflicting_pins(self):
        path = 'F:/davinci_m5_learn/item.dll'
        with self.assertRaises(ValueError):
            bench_external.external_pins(self.manifest({'D:/davinci_m5_learn/item.dll': 'a' * 64}))
        with self.assertRaises(ValueError):
            bench_external.external_pins(self.manifest({'F:/davinci_m5_learn/../item.dll': 'a' * 64}))
        with self.assertRaises(ValueError):
            bench_external.external_pins(self.manifest({path: 'a' * 64}, {path: 'b' * 64}))

    def test_check_external_reports_match_missing_and_mismatch_with_streamed_hashes(self):
        payload = b'fixture payload' * 1000
        good_hash = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / 'davinci_m5_learn'
            nested = root / 'nested'
            nested.mkdir(parents=True)
            (nested / 'good.bin').write_bytes(payload)
            manifest = self.manifest({
                'F:/davinci_m5_learn/nested/good.bin': good_hash,
                'F:/davinci_m5_learn/nested/missing.bin': '0' * 64,
            })
            manifest_path = Path(td) / 'manifest.json'
            manifest_path.write_text(json.dumps(manifest), encoding='utf-8')

            result = bench_external.check_external(root, manifest_path)
            self.assertEqual(result['checked'], 1)
            self.assertEqual(result['matched'], 1)
            self.assertEqual(result['expected'], 2)
            self.assertEqual(result['missing'], ['nested/missing.bin'])
            self.assertEqual(result['mismatched'], [])
            self.assertFalse(result['complete'])

            (nested / 'missing.bin').write_bytes(b'wrong')
            result = bench_external.check_external(root, manifest_path)
            self.assertEqual(result['checked'], 2)
            self.assertEqual(result['matched'], 1)
            self.assertEqual(result['missing'], [])
            self.assertEqual(result['mismatched'], ['nested/missing.bin'])
            self.assertEqual(result['files']['nested/missing.bin']['actual_sha256'], hashlib.sha256(b'wrong').hexdigest())


class ExternalMappingTests(unittest.TestCase):
    def root(self, td):
        root = Path(td) / 'davinci_m5_learn'
        root.mkdir()
        return root

    def raw_target_for(self, path):
        return '\\??\\' + str(Path(path).resolve())

    def test_occupied_drive_refuses_without_creating_or_removing_mapping(self):
        with tempfile.TemporaryDirectory() as td:
            root = self.root(td)
            with (mock.patch.object(bench_external, 'verify_precondition', return_value={'complete': True}),
                  mock.patch.object(bench_external, 'samefile_if_present', return_value=False),
                  mock.patch.object(bench_external, 'drive_letter_reserved', return_value=True),
                  mock.patch.object(bench_external, 'create_subst') as create,
                  mock.patch.object(bench_external, 'remove_dos_device_exact') as remove):
                with self.assertRaisesRegex(ValueError, 'occupied'):
                    with bench_external.mapped_external_root(root):
                        pass
        create.assert_not_called()
        remove.assert_not_called()

    def test_mapping_is_created_and_exactly_cleaned_up_on_child_exception_when_still_owned(self):
        child_error = RuntimeError('child failed')
        with tempfile.TemporaryDirectory() as td:
            root = self.root(td)
            parent = root.resolve().parent
            raw_target = self.raw_target_for(parent)
            with (mock.patch.object(bench_external, 'verify_precondition', return_value={'complete': True}),
                  mock.patch.object(bench_external, 'samefile_if_present', side_effect=[False, True]),
                  mock.patch.object(bench_external, 'drive_letter_reserved', return_value=False),
                  mock.patch.object(bench_external, 'query_dos_device', return_value=raw_target),
                  mock.patch.object(bench_external, 'create_subst') as create,
                  mock.patch.object(bench_external, 'remove_dos_device_exact') as remove):
                with self.assertRaises(RuntimeError) as caught:
                    with bench_external.mapped_external_root(root):
                        raise child_error
        self.assertIs(caught.exception, child_error)
        create.assert_called_once_with('F:', parent)
        remove.assert_called_once_with('F:', raw_target)

    def test_changed_mapping_is_refused_and_exact_removal_is_not_called(self):
        with tempfile.TemporaryDirectory() as td:
            root = self.root(td)
            changed_target = self.raw_target_for(Path(td) / 'someone-else')
            with (mock.patch.object(bench_external, 'verify_precondition', return_value={'complete': True}),
                  mock.patch.object(bench_external, 'samefile_if_present', side_effect=[False, True]),
                  mock.patch.object(bench_external, 'drive_letter_reserved', return_value=False),
                  mock.patch.object(bench_external, 'query_dos_device', return_value=changed_target),
                  mock.patch.object(bench_external, 'create_subst'),
                  mock.patch.object(bench_external, 'remove_dos_device_exact') as remove):
                with self.assertRaisesRegex(RuntimeError, 'clean up'):
                    with bench_external.mapped_external_root(root):
                        raise RuntimeError('child failed')
        remove.assert_not_called()

    def test_exact_removal_uses_raw_target_exact_match_flags_and_verified_target(self):
        raw_target = '\\??\\D:\\artifact-copy'
        kernel = mock.Mock()
        kernel.DefineDosDeviceW.return_value = 1
        with mock.patch.object(bench_external, 'kernel32', return_value=kernel):
            bench_external.remove_dos_device_exact('F:', raw_target)
        kernel.DefineDosDeviceW.assert_called_once_with(0x1 | 0x2 | 0x4, 'F:', raw_target)

    def test_exact_removal_failure_raises_without_fallback(self):
        raw_target = '\\??\\D:\\artifact-copy'
        kernel = mock.Mock()
        kernel.DefineDosDeviceW.return_value = 0
        with (mock.patch.object(bench_external, 'kernel32', return_value=kernel),
              mock.patch.object(bench_external.ctypes, 'get_last_error', return_value=5)):
            with self.assertRaisesRegex(RuntimeError, 'Windows error 5'):
                bench_external.remove_dos_device_exact('F:', raw_target)

    def test_unc_device_target_decodes_to_two_leading_slashes(self):
        decoded = bench_external.decode_device_target('\\??\\UNC\\server\\share')
        self.assertTrue(decoded.startswith('\\\\'))
        self.assertIn('server', decoded)
        self.assertIn('share', decoded)

    def test_physical_frozen_root_is_used_without_mapping(self):
        with tempfile.TemporaryDirectory() as td:
            root = self.root(td)
            with (mock.patch.object(bench_external, 'verify_precondition', return_value={'complete': True}),
                  mock.patch.object(bench_external, 'samefile_if_present', return_value=True),
                  mock.patch.object(bench_external, 'create_subst') as create,
                  mock.patch.object(bench_external, 'remove_dos_device_exact') as remove):
                with bench_external.mapped_external_root(root):
                    pass
        create.assert_not_called()
        remove.assert_not_called()


class BenchCliTests(unittest.TestCase):
    def test_run_offline_forwards_strict_flags_absolute_out_and_no_live_invocation(self):
        completed = SimpleNamespace(returncode=0)
        calls = []

        class FakeExternal:
            @staticmethod
            def mapped_external_root(root):
                class Context:
                    def __enter__(self):
                        calls.append(('root', root))

                    def __exit__(self, exc_type, exc, tb):
                        return False

                return Context()

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / 'fresh-report.json'
            root = Path(td) / 'davinci_m5_learn'
            with (mock.patch.object(bench, 'bench_external_module', return_value=FakeExternal),
                  mock.patch.object(bench.subprocess, 'run', return_value=completed) as run):
                code = bench.main([
                    'run', 'offline', '--out', str(out), '--require-data', '--require-external',
                    '--external-root', str(root),
                ])
        self.assertEqual(code, 0)
        command = run.call_args.args[0]
        self.assertEqual(command[:3], [sys.executable, '-B', str(bench.ROOT / 'scripts' / 'tests' / 'run_offline_suite.py')])
        self.assertEqual(command[3], '--out')
        self.assertEqual(command[4], str(out.resolve()))
        self.assertTrue(Path(command[4]).is_absolute())
        self.assertEqual(command[5:], ['--require-data', '--require-external'])
        self.assertEqual(run.call_args.kwargs['cwd'], bench.ROOT)
        self.assertEqual(calls, [('root', root)])

    def test_run_offline_returns_child_failure_code(self):
        completed = SimpleNamespace(returncode=7)

        class FakeExternal:
            @staticmethod
            def mapped_external_root(root):
                class Context:
                    def __enter__(self):
                        pass

                    def __exit__(self, exc_type, exc, tb):
                        return False

                return Context()

        with tempfile.TemporaryDirectory() as td:
            with (mock.patch.object(bench, 'bench_external_module', return_value=FakeExternal),
                  mock.patch.object(bench.subprocess, 'run', return_value=completed),
                  mock.patch('sys.stderr')):
                code = bench.main(['run', 'offline', '--out', str(Path(td) / 'fresh.json')])
        self.assertEqual(code, 7)

    def test_check_external_requires_option_or_environment(self):
        with mock.patch.dict('os.environ', {}, clear=True):
            with self.assertRaises(SystemExit) as caught, mock.patch('sys.stderr'):
                bench.main(['check-external'])
        self.assertEqual(caught.exception.code, 2)

    def test_external_root_help_names_environment_variable_and_not_drive_root(self):
        parser = bench.build_parser()
        help_text = parser.format_help()
        for action in parser._subparsers._group_actions:
            for choice in getattr(action, 'choices', {}).values():
                help_text += choice.format_help()
        self.assertIn('DAVINCI_M5_LEARN', help_text)
        self.assertIn('drive root', help_text)


if __name__ == '__main__':
    unittest.main()
