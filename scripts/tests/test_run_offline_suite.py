"""Unit tests for raw-data gating in the fresh-clone offline suite."""
import hashlib
import io
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_offline_suite import EXTERNAL_SKIP_PREFIX, SKIP_PREFIX, build_failure_details, gate_suite, iter_tests


def dummy_test():
    class DummyDataCase(unittest.TestCase):
        def test_example(self):
            pass

    return DummyDataCase('test_example')


def only_test(suite):
    tests = list(iter_tests(suite))
    assert len(tests) == 1
    return tests[0]


def custom_test(test_id):
    class CustomCase(unittest.TestCase):
        def runTest(self):
            pass

    case = CustomCase()
    case.id = lambda: test_id
    return case


def module_manifest(module, path):
    return {'modules': {module: {'external_files': {str(path): '0' * 64}, 'reason': 'external'}}}


class OfflineGateTests(unittest.TestCase):
    def manifest(self, test, files):
        return {'tests': {test.id(): {'files': files}}}

    def test_absent_file_is_replaced_by_explicit_data_skip(self):
        case = dummy_test()
        manifest = self.manifest(case, {'missing.bin': '0' * 64})
        with tempfile.TemporaryDirectory() as td:
            gated, missing, missing_external = gate_suite(unittest.TestSuite([case]), manifest, td)
            result = unittest.TestResult()
            gated.run(result)
        self.assertEqual(missing, {case.id(): ['missing.bin']})
        self.assertEqual(len(result.skipped), 1)
        self.assertTrue(result.skipped[0][1].startswith(SKIP_PREFIX))
        self.assertIn('1 missing files; first missing: missing.bin', result.skipped[0][1])

    def test_present_file_is_not_gated(self):
        case = dummy_test()
        with tempfile.TemporaryDirectory() as td:
            payload = b'present'
            (Path(td) / 'present.bin').write_bytes(payload)
            manifest = self.manifest(case, {'present.bin': hashlib.sha256(payload).hexdigest()})
            gated, missing, missing_external = gate_suite(unittest.TestSuite([case]), manifest, td)
            self.assertIs(only_test(gated), case)
            self.assertEqual(missing, {})

    def test_present_file_with_different_hash_is_not_gated(self):
        case = dummy_test()
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / 'present.bin').write_bytes(b'not the pinned bytes')
            manifest = self.manifest(case, {'present.bin': '0' * 64})
            gated, missing, missing_external = gate_suite(unittest.TestSuite([case]), manifest, td)
            self.assertIs(only_test(gated), case)
            self.assertEqual(missing, {})

    def test_require_data_is_not_gated_even_when_absent(self):
        case = dummy_test()
        manifest = self.manifest(case, {'missing.bin': '0' * 64})
        with tempfile.TemporaryDirectory() as td:
            gated, missing, missing_external = gate_suite(unittest.TestSuite([case]), manifest, td, require_data=True)
            self.assertIs(only_test(gated), case)
            self.assertEqual(missing, {case.id(): ['missing.bin']})

    def test_missing_test_level_external_artifact_gates_test(self):
        case = dummy_test()
        with tempfile.TemporaryDirectory() as td:
            missing_path = Path(td) / 'missing-model.pt'
            manifest = {'tests': {case.id(): {
                'files': {},
                'external_files': {str(missing_path): '0' * 64},
            }}}
            gated, missing, missing_external = gate_suite(unittest.TestSuite([case]), manifest, td)
            result = unittest.TestResult()
            gated.run(result)
        self.assertEqual(missing_external, {case.id(): [str(missing_path)]})
        self.assertEqual(len(result.skipped), 1)
        self.assertTrue(result.skipped[0][1].startswith(EXTERNAL_SKIP_PREFIX))
        self.assertIn('first missing: ' + str(missing_path), result.skipped[0][1])

    def test_missing_external_artifact_gates_normal_module_test_id(self):
        case = custom_test('pose_kernel.Tests.test_example')
        with tempfile.TemporaryDirectory() as td:
            missing_path = Path(td) / 'missing.dll'
            manifest = module_manifest('pose_kernel', missing_path)
            gated, missing, missing_external = gate_suite(unittest.TestSuite([case]), manifest, td)
            result = unittest.TestResult()
            gated.run(result)
        self.assertEqual(missing_external, {'pose_kernel': [str(missing_path)]})
        self.assertEqual(len(result.skipped), 1)
        self.assertTrue(result.skipped[0][1].startswith(EXTERNAL_SKIP_PREFIX))
        self.assertIn('first missing: ' + str(missing_path), result.skipped[0][1])

    def test_missing_external_artifact_gates_failed_import_id(self):
        case = custom_test('unittest.loader._FailedTest.pose_kernel')
        with tempfile.TemporaryDirectory() as td:
            missing_path = Path(td) / 'missing.dll'
            manifest = module_manifest('pose_kernel', missing_path)
            gated, missing, missing_external = gate_suite(unittest.TestSuite([case]), manifest, td)
            result = unittest.TestResult()
            gated.run(result)
        self.assertEqual(len(result.skipped), 1)
        self.assertTrue(result.skipped[0][1].startswith(EXTERNAL_SKIP_PREFIX))

    def test_require_data_does_not_bypass_external_artifact_gating(self):
        case = custom_test('pose_kernel.Tests.test_example')
        with tempfile.TemporaryDirectory() as td:
            missing_path = Path(td) / 'missing.dll'
            manifest = module_manifest('pose_kernel', missing_path)
            gated, missing, missing_external = gate_suite(
                unittest.TestSuite([case]), manifest, td, require_data=True)
            result = unittest.TestResult()
            gated.run(result)
        self.assertEqual(len(result.skipped), 1)
        self.assertTrue(result.skipped[0][1].startswith(EXTERNAL_SKIP_PREFIX))
        self.assertEqual(missing_external, {'pose_kernel': [str(missing_path)]})

    def test_require_external_bypasses_external_artifact_gating(self):
        case = custom_test('pose_kernel.Tests.test_example')
        with tempfile.TemporaryDirectory() as td:
            missing_path = Path(td) / 'missing.dll'
            manifest = module_manifest('pose_kernel', missing_path)
            gated, missing, missing_external = gate_suite(
                unittest.TestSuite([case]), manifest, td, require_external=True)
            self.assertIs(only_test(gated), case)
            self.assertEqual(missing_external, {'pose_kernel': [str(missing_path)]})

    def test_require_external_does_not_bypass_raw_data_gating(self):
        case = dummy_test()
        manifest = self.manifest(case, {'missing.bin': '0' * 64})
        with tempfile.TemporaryDirectory() as td:
            gated, missing, missing_external = gate_suite(
                unittest.TestSuite([case]), manifest, td, require_external=True)
            result = unittest.TestResult()
            gated.run(result)
        self.assertEqual(missing, {case.id(): ['missing.bin']})
        self.assertEqual(len(result.skipped), 1)
        self.assertTrue(result.skipped[0][1].startswith(SKIP_PREFIX))

    def test_stale_external_module_entry_is_an_error(self):
        case = custom_test('other_module.Tests.test_example')
        with tempfile.TemporaryDirectory() as td:
            manifest = module_manifest('pose_kernel', Path(td) / 'missing.dll')
            with self.assertRaises(ValueError):
                gate_suite(unittest.TestSuite([case]), manifest, td)

    def test_missing_module_tolerates_test_entries_hidden_by_failed_import(self):
        case = custom_test('unittest.loader._FailedTest.pose_kernel')
        with tempfile.TemporaryDirectory() as td:
            missing_path = Path(td) / 'missing.dll'
            manifest = module_manifest('pose_kernel', missing_path)
            manifest['tests'] = {'pose_kernel.Tests.test_example': {
                'files': {},
                'external_files': {str(missing_path): '0' * 64},
            }}
            gated, missing, missing_external = gate_suite(unittest.TestSuite([case]), manifest, td)
            result = unittest.TestResult()
            gated.run(result)
        self.assertEqual(len(result.skipped), 1)
        self.assertTrue(result.skipped[0][1].startswith(EXTERNAL_SKIP_PREFIX))

    def test_failure_details_use_the_last_nonempty_traceback_line(self):
        case = dummy_test()
        long_message = 'x' * 320
        details = build_failure_details(
            [(case, 'Traceback\n\nAssertionError: first failure\n')],
            [(case, 'Traceback\nRuntimeError: ' + long_message)],
        )
        self.assertEqual(details[0], {
            'test': case.id(),
            'kind': 'failure',
            'message': 'AssertionError: first failure',
        })
        self.assertEqual(details[1]['kind'], 'error')
        self.assertEqual(details[1]['message'], 'RuntimeError: ' + 'x' * 286)
        self.assertEqual(len(details[1]['message']), 300)

    def test_unknown_manifest_test_id_is_an_error(self):
        case = dummy_test()
        manifest = {'tests': {'no.such.Test': {'files': {}}}}
        with tempfile.TemporaryDirectory() as td, self.assertRaises(ValueError):
            gate_suite(unittest.TestSuite([case]), manifest, td)


if __name__ == '__main__':
    unittest.main()
