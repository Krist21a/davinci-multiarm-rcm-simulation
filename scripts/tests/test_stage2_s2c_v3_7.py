import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
for part in ('scripts/learn','scripts/task'):
    sys.path.insert(0,str(ROOT/part))

import s2c_preflight_v3_7 as pre
import s2c_protocol_v3_7 as c
import run_stage2_s2c_closed_loop_v3_7 as runner


class V37WrapperTests(unittest.TestCase):
    def test_protocol_parent_matrix_gates_paths_and_runner_identity_without_holdout_reads(self):
        self.assertEqual(c.PARENT,c.frozen.OUT/'delivery_manifest.json')
        self.assertEqual(c.PARENT_SHA,'ed454208abc00e0ace651b93085b12dd7f3a7d85cc1d53bfdbf84bd2387b1cb5')
        def no_read(*args,**kwargs):
            raise AssertionError('holdout file read while constructing matrix')
        with mock.patch('builtins.open',side_effect=no_read), \
                mock.patch.object(Path,'read_bytes',side_effect=no_read), \
                mock.patch.object(Path,'read_text',side_effect=no_read), \
                mock.patch.object(np,'load',side_effect=no_read):
            expected=c.frozen.matrix()
            actual=c.matrix()
        self.assertEqual(actual,expected)
        self.assertEqual(len(c.GATES),8)
        self.assertEqual(c.GATES,c.frozen.GATES)
        self.assertEqual(len(c.ONLINE),9)
        self.assertEqual(c.ONLINE,c.frozen.ONLINE)
        self.assertIs(runner.Pipe,runner.frozen.Pipe)
        self.assertIs(runner.Station,runner.frozen.Station)
        self.assertNotEqual(c.OUT,c.frozen.OUT)
        self.assertNotEqual(Path(runner.__file__).resolve(),Path(runner.frozen.__file__).resolve())

    def test_telemetry_exact_commands_shell_false_and_decoded_fields(self):
        completed=SimpleNamespace(returncode=0,stdout=b'OK',stderr=b'')
        with mock.patch.object(pre.subprocess,'run',return_value=completed) as run:
            got=pre.telemetry()
        self.assertEqual(run.call_count,2)
        expected=(
            ['powercfg','/getactivescheme'],
            ['nvidia-smi','--query-gpu=name,pstate,clocks.gr,clocks.mem,power.draw,clocks_event_reasons.active','--format=csv,noheader'],
        )
        for call,argv in zip(run.call_args_list,expected):
            self.assertEqual(call.args[0],argv)
            self.assertIs(call.kwargs.get('shell'),False)
        self.assertTrue({'powercfg','nvidia_smi'}<=set(got))
        for key in ('powercfg','nvidia_smi'):
            self.assertEqual(got[key]['stdout'],'OK')
            self.assertEqual(got[key]['returncode'],0)

    def test_cold_wraps_frozen_once_with_before_after_telemetry_even_on_exception(self):
        def exercise(frozen_impl):
            events=[]
            outputs=iter(({'mark':'before'},{'mark':'after'}))
            def telemetry():
                events.append('telemetry')
                return next(outputs)
            def frozen_cold(garg,rarg):
                events.append('cold')
                return frozen_impl()
            g=object();result={};raised=False
            with mock.patch.object(pre,'telemetry',side_effect=telemetry), \
                    mock.patch.object(pre.frozen,'cold',side_effect=frozen_cold) as frozen_call:
                try:
                    returned=pre.cold(g,result)
                except RuntimeError:
                    raised=True;returned=None
            return events,result,frozen_call,returned,raised,g

        events,result,frozen_call,returned,raised,g=exercise(lambda:True)
        self.assertFalse(raised)
        self.assertIs(returned,True)
        self.assertEqual(events,['telemetry','cold','telemetry'])
        frozen_call.assert_called_once_with(g,result)
        self.assertEqual(frozen_call.call_args.args,(g,result))
        self.assertEqual(frozen_call.call_args.kwargs,{})
        self.assertEqual(result['host_telemetry']['before'],{'mark':'before'})
        self.assertEqual(result['host_telemetry']['after'],{'mark':'after'})

        def raise_benchmark():
            raise RuntimeError('benchmark failed')
        events,result,frozen_call,returned,raised,g=exercise(raise_benchmark)
        self.assertTrue(raised)
        self.assertEqual(events,['telemetry','cold','telemetry'])
        self.assertEqual(frozen_call.call_count,1)
        self.assertEqual(frozen_call.call_args.args,(g,result))
        self.assertEqual(frozen_call.call_args.kwargs,{})
        self.assertEqual(result['host_telemetry']['before'],{'mark':'before'})
        self.assertEqual(result['host_telemetry']['after'],{'mark':'after'})

    def test_worker_pattern_windows_commandlines_and_filename_boundaries(self):
        pattern=c.WORKER_PATTERN
        rx=pattern if hasattr(pattern,'search') else re.compile(pattern,re.IGNORECASE)
        self.assertTrue(rx.flags&re.IGNORECASE)
        positives=(
            r'C:\repo\scripts\learn\s2c_preflight_worker_v3_6.py',
            r'"C:\repo with spaces\scripts\learn\s2c_preflight_worker_v3_6.py" shared-memory ready',
            r'python.exe -B "D:\repo with spaces\scripts\learn\s2c_online_perception_v3_6.py" shared-memory',
            r'D:\repo\scripts\learn\S2C_ONLINE_PERCEPTION_V3_6.PY --arg',
        )
        for command in positives:
            self.assertIsNotNone(rx.search(command),command)
        negatives=(
            r'D:\repo\scripts\task\run_stage2_s2c_closed_loop_v3_7.py',
            r'D:\repo\scripts\learn\s2c_online_perception_v3_5.py',
            r'D:\repo\scripts\learn\s2c_preflight_worker_v3_5.py',
            r'D:\repo\scripts\learn\s2c_online_perception_v3_6.py.bak',
            r'D:\repo\scripts\learn\s2c_preflight_worker_v3_6.py.bak',
            r'D:\repo\scripts\learn\fake_s2c_online_perception_v3_6.py',
            r'D:\repo\scripts\learn\fake_s2c_preflight_worker_v3_6.py',
        )
        for command in negatives:
            self.assertIsNone(rx.search(command),command)


if __name__=='__main__':unittest.main()
