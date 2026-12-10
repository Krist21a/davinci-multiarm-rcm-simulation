from pathlib import Path
from types import ModuleType,SimpleNamespace
from unittest.mock import patch
import ast
import inspect
import sys
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/learn'))
RUNNER=ROOT/'scripts/task/run_stage2_s2b_m6a_v2.py'


class RunnerNamespaceTests(unittest.TestCase):
    def test_ensure_is_real_helper_and_unqualified_require_is_not_hijacked(self):
        source=RUNNER.read_text(encoding='ascii')
        tree=ast.parse(source,str(RUNNER))
        self.assertFalse(any(isinstance(n,ast.Name) and n.id=='require' and isinstance(n.ctx,(ast.Load,ast.Store)) for n in ast.walk(tree)))
        self.assertIsInstance(tree.body[-1],ast.If)
        tree.body=tree.body[:-1]
        mod=ModuleType('__main__')
        mod.__file__=str(RUNNER)
        fake_protocol=ModuleType('s2b_protocol_v2')
        fake_protocol.read=lambda p:{'fixture':{}}
        def require(one_argument):
            raise AssertionError('unqualified require hijacked')
        mod.require=require
        with patch.dict(sys.modules,{'__main__':mod,'s2b_protocol_v2':fake_protocol}):
            exec(compile(ast.Module(tree.body,[]),str(RUNNER),'exec'),mod.__dict__)
        mod._ensure(True,'test')
        with self.assertRaises(mod.drv.MotionVeto):
            mod._ensure(False,'expected')
        world=SimpleNamespace(truth=SimpleNamespace(strict=False))
        with self.assertRaises(mod.drv.MotionVeto):
            mod.setup(world)


class PrewarmTests(unittest.TestCase):
    def test_exactly_five_zero_inputs_none_reference_sync_before_serve_and_no_latch(self):
        import s2b_m6a_worker_v2 as worker
        calls=[]
        class Observer:
            reference=None
            token=None
            reference_attempted=False
            last_tick=-1
            def infer(self,x,k,token):
                calls.append((x.copy(),k.copy(),token))
                return None,0.,None
        class Cuda:
            def __init__(self):
                self.count=0
            def synchronize(self):
                self.count+=1
        cuda=Cuda()
        count=worker.prewarm(Observer(),SimpleNamespace(cuda=cuda))
        self.assertEqual(count,5)
        self.assertEqual(len(calls),5)
        for x,k,token in calls:
            self.assertEqual(x.shape,(4,512,512))
            self.assertEqual(x.dtype,np.float32)
            self.assertFalse(x.any())
            self.assertEqual(k.dtype,np.float32)
            np.testing.assert_array_equal(k[2:],np.array([255.5,255.5],dtype=np.float32))
            self.assertIsNone(token)
        self.assertEqual(cuda.count,1)
        main=inspect.getsource(worker.main)
        self.assertLess(main.index('prewarm(observer,torch)'),main.index('serve(observer,argv[1],warmups)'))


if __name__=='__main__':
    unittest.main()
