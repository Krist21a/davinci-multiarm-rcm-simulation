"""Mocked dispatch tests for the one-shot fixed-policy engineering command."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

import bench


class FixedIdentityCliTests(unittest.TestCase):
    def test_omitting_registered_batch_flag_fails_argparse_without_subprocess(self):
        with mock.patch.object(bench.subprocess, 'run') as run, mock.patch('sys.stderr'):
            with self.assertRaises(SystemExit) as caught:
                bench.main(['run', 'fixed-identity'])
        self.assertEqual(caught.exception.code, 2)
        run.assert_not_called()

    def test_registered_batch_flag_invokes_exact_child_and_forwards_nonzero(self):
        completed = SimpleNamespace(returncode=9)
        with mock.patch.object(bench.subprocess, 'run', return_value=completed) as run:
            code = bench.main(['run', 'fixed-identity', '--run-registered-batch'])
        self.assertEqual(code, 9)
        runner = bench.SCRIPTS / 'task' / 'marked_fixed_identity_v1.py'
        run.assert_called_once_with(
            [sys.executable, '-B', str(runner), '--run-registered-batch'], cwd=bench.ROOT)


if __name__ == '__main__':
    unittest.main()
