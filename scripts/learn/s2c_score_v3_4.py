"""Independent v3.4 regression/episode evidence; do not use scorer records in control."""
import sys
import unittest

import s2c_protocol_v3_4 as c
import s2c_score_v3 as original
import s2c_episode_score_v3_4 as scoring


def regress(mode):
    c.require_smoke()
    if mode=='main':
        c.bind(original.regress,c=c)(mode)
        return
    assert mode=='learning'
    g=c.start('regression')
    fixtures={c.v1.MODELS.with_name('u3a_1')/'hits_v1.dll':c.read(c.A1)['fast_kernel_sha256']}
    fixtures.update({c.v1.MODELS/f'detector_v4_2_world_b_{v}.pt':c.read(c.A1)['frozen_detector'][v] for v in ('main','hd')})
    for path,h in fixtures.items():g.allowed.add(path);c.checked(path,h)
    loader=unittest.defaultTestLoader;s=loader.discover(str(c.HERE),pattern='test_*.py')
    s.addTests(loader.loadTestsFromName('s2u3b1_learning_tests'))
    sys.path.insert(0,str(c.TEST.parent))
    for name in ('test_stage2_u3b_1_v1','test_stage2_s2b_m6a_v1','test_stage2_s2b_m6a_v2','test_stage2_s2c_v1',
                 'test_stage2_s2c_permits_v1','test_stage2_s2c_v2','test_stage2_s2c_v3','test_stage2_s2c_v3_2','test_stage2_s2c_v3_3','test_stage2_s2c_v3_4'):
        s.addTests(loader.loadTestsFromName(name))
    def names(suite):
        return [n for x in suite for n in names(x)] if isinstance(suite,unittest.TestSuite) else [suite.id()]
    ids=names(s);assert len(ids)==len(set(ids))
    r=unittest.TextTestRunner(verbosity=1).run(s)
    c.put(c.LEARN,dict(success=r.wasSuccessful() and not r.skipped,tests_run=r.testsRun,tests=ids,skipped=len(r.skipped),
        failures=len(r.failures),errors=len(r.errors),details=[str(t)+': '+e for t,e in [*r.errors,*r.failures]]))
    if not c.read(c.LEARN)['success']:raise RuntimeError('learning regression failed')


def live():
    summary,gates,ext=c.bind(original.live,c=c,frozen=scoring)()
    for row in summary['trajectories']:
        events=row['events']
        fixture=next((e for e in events if e['kind']=='fixture_checkpoint'),None)
        recovered=[e['tick'] for e in events if fixture and e['world_tick']>=fixture['world_tick'] and
            e['kind']=='support' and e['transition']=='COMPLETE']
        if row['recovery_confirmed_after_injection'] and recovered:
            check=next(f for f in row['decisions'] if f['tick']==recovered[0] and f['state']=='HOLD')
            pairs=check['offline_outer_gaps']
            row['recovered_residual_mm']=max(abs(v['median_mm']) for v in pairs.values())
        else:row['recovered_residual_mm']=None
    return summary,gates,ext


seal=c.bind(original.seal,c=c,live=live,frozen=scoring)


if __name__=='__main__':
    if sys.argv[1]=='seal':seal()
    else:regress(sys.argv[1])
