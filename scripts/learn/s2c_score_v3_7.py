"""Use frozen v3.6 episode scoring and acceptance gates on the new receipts."""
import sys
import unittest

import s2c_protocol_v3_7 as c
import s2c_score_v3_6 as frozen


def regress(mode):
    c.require_smoke()
    if mode=='main':
        c.bind(frozen.original.regress,c=c)(mode)
        return
    assert mode=='learning'
    g=c.start('regression')
    fixtures={c.v1.MODELS.with_name('u3a_1')/'hits_v1.dll':c.read(c.A1)['fast_kernel_sha256']}
    fixtures.update({c.v1.MODELS/f'detector_v4_2_world_b_{v}.pt':c.read(c.A1)['frozen_detector'][v] for v in ('main','hd')})
    for p,h in fixtures.items():g.allowed.add(p);c.checked(p,h)
    loader=unittest.defaultTestLoader
    suite=loader.discover(str(c.HERE),pattern='test_*.py')
    suite.addTests(loader.loadTestsFromName('s2u3b1_learning_tests'))
    sys.path.insert(0,str(c.TEST.parent))
    for name in ('test_stage2_u3b_1_v1','test_stage2_s2b_m6a_v1','test_stage2_s2b_m6a_v2','test_stage2_s2c_v1',
                 'test_stage2_s2c_permits_v1','test_stage2_s2c_v2','test_stage2_s2c_v3','test_stage2_s2c_v3_2',
                 'test_stage2_s2c_v3_3','test_stage2_s2c_v3_4','test_stage2_s2c_v3_5','test_stage2_s2c_v3_6',c.TEST.stem):
        suite.addTests(loader.loadTestsFromName(name))
    def names(s):
        return [n for x in s for n in names(x)] if isinstance(s,unittest.TestSuite) else [s.id()]
    ids=names(suite);assert len(ids)==len(set(ids))
    assert [i for i in ids if not i.startswith(c.TEST.stem+'.')]==c.read(c.frozen.LEARN)['tests']
    r=unittest.TextTestRunner(verbosity=1).run(suite)
    c.put(c.LEARN,dict(success=r.wasSuccessful() and not r.skipped,tests_run=r.testsRun,tests=ids,skipped=len(r.skipped),
        failures=len(r.failures),errors=len(r.errors),details=[str(t)+': '+e for t,e in [*r.errors,*r.failures]]))
    if not c.read(c.LEARN)['success']:raise RuntimeError('learning regression failed')


live=c.bind(frozen.live,c=c)


def seal(early_failure=None):
    assert not c.observer_pids(),'observer process leak'
    c.bind(frozen.seal,c=c,live=live)(early_failure)


if __name__=='__main__':
    if sys.argv[1]=='seal':seal()
    elif sys.argv[1]=='early-stop':seal(sys.argv[2])
    else:regress(sys.argv[1])
