"""Mocked dispatch tests for the one-shot fixed-policy engineering command."""
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS / 'task'))

import bench
import marked_fixed_identity_v1 as implementation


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
        runner = bench.SCRIPTS / 'task' / 'launch_marked_fixed_identity.py'
        run.assert_called_once_with(
            [sys.executable, '-B', str(runner), '--run-registered-batch'], cwd=bench.ROOT)

    def test_launcher_keeps_registered_runner_require_guard_outside_main(self):
        launcher = bench.SCRIPTS / 'task' / 'launch_marked_fixed_identity.py'
        registered_require = implementation.require

        def stand_in():
            sys.modules['__main__'].__dict__['require'] = lambda name: None
            implementation.require(True, 'RPC must not replace runner guard')
            return 0

        execute = mock.Mock(side_effect=stand_in)
        with (mock.patch.object(implementation, 'execute', execute),
              mock.patch.object(sys, 'argv', [str(launcher), '--run-registered-batch'])):
            with self.assertRaises(SystemExit) as caught:
                runpy.run_path(str(launcher), run_name='__main__')
        self.assertEqual(caught.exception.code, 0)
        execute.assert_called_once_with()
        self.assertIs(implementation.require, registered_require)


if __name__ == '__main__':
    unittest.main()
