"""Mocked dispatch tests for the one-shot v2 engineering command."""
from pathlib import Path
import runpy
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

import bench


class FixedIdentityV2CliTests(unittest.TestCase):
    def test_omitting_registered_batch_flag_fails_argparse_without_subprocess(self):
        with mock.patch.object(bench.subprocess, 'run') as run, mock.patch('sys.stderr'):
            with self.assertRaises(SystemExit) as caught:
                bench.main(['run', 'fixed-identity-v2'])
        self.assertEqual(caught.exception.code, 2)
        run.assert_not_called()

    def test_registered_batch_flag_invokes_exact_v2_child_and_forwards_returncode(self):
        completed = SimpleNamespace(returncode=6)
        with mock.patch.object(bench.subprocess, 'run', return_value=completed) as run:
            code = bench.main(['run', 'fixed-identity-v2', '--run-registered-batch'])
        self.assertEqual(code, 6)
        runner = bench.SCRIPTS / 'task' / 'launch_marked_fixed_identity_v2.py'
        run.assert_called_once_with(
            [sys.executable, '-B', str(runner), '--run-registered-batch'], cwd=bench.ROOT)

    def test_launcher_is_inert_when_rpc_writes_require_into_main(self):
        launcher = bench.SCRIPTS / 'task' / 'launch_marked_fixed_identity_v2.py'
        implementation = ModuleType('marked_fixed_identity_v2')

        def require(ok, message):
            if not ok:
                raise ValueError(message)

        implementation.require = require

        def stand_in():
            sys.modules['__main__'].__dict__['require'] = lambda name: None
            implementation.require(True, 'RPC must not replace runner guard')
            return 0

        implementation.execute = mock.Mock(side_effect=stand_in)
        with (mock.patch.dict(sys.modules, {'marked_fixed_identity_v2': implementation}),
              mock.patch.object(sys, 'argv', [str(launcher), '--run-registered-batch'])):
            with self.assertRaises(SystemExit) as caught:
                runpy.run_path(str(launcher), run_name='__main__')
        self.assertEqual(caught.exception.code, 0)
        implementation.execute.assert_called_once_with()
        self.assertIs(implementation.require, require)


if __name__ == '__main__':
    unittest.main()
