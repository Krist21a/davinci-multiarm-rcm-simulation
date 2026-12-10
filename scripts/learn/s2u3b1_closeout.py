"""Close the corrected offline study without replacing any previously signed evidence."""
from pathlib import Path
import runpy
import sys
import unittest

import s2u3b1_protocol as c


def regress(mode):
    g=c.start('regression');g.allowed.update(c.io.MODELS/f'detector_v4_2_world_b_{v}.pt' for v in c.VIEWS)
    if mode=='main':
        p=c.ROOT/'scripts/tests/run_regressions.py';sys.path.insert(0,str(p.parent));sys.argv=[str(p),'--out',str(c.REG)]
        runpy.run_path(str(p),run_name='__main__')
    else:
        loader=unittest.defaultTestLoader;suite=loader.discover(str(c.HERE),pattern='test_*.py')
        suite.addTests(loader.loadTestsFromName('s2u3b1_learning_tests'))
        sys.path.insert(0,str(c.ROOT/'scripts/tests'));suite.addTests(loader.loadTestsFromName('test_stage2_u3b_1_v1'))
        def ids(s):return [n for x in s for n in ids(x)] if isinstance(s,unittest.TestSuite) else [s.id()]
        names=ids(suite);r=unittest.TextTestRunner(verbosity=1).run(suite)
        c.put(c.LEARN,dict(tests_run=r.testsRun,tests=names,success=r.wasSuccessful() and not r.skipped,errors=len(r.errors),
            failures=len(r.failures),skipped=len(r.skipped),details=[str(t)+': '+e for t,e in [*r.errors,*r.failures]]))
        if not c.read(c.LEARN)['success']:raise RuntimeError('learning test failure')


def seal():
    from diag_stage2_world_b_bounds_v1 import history,pid_list
    from throughput_probe import port_open
    g=c.start('seal');o=c.OUT;arc=c.read(c.PARENT);archives={}
    for folder in (c.D,c.io.OUT,c.A1,c.old.OUT):
        path=folder/'delivery_manifest.json'
        h=c.PINS.get(path,c.read(c.A1/'delivery_manifest.json')['original_delivery'])
        a=c.read(c.checked(path,h))
        for n,digest in a['sha256'].items():c.checked(c.ROOT/n,digest)
        assert {(c.ROOT/n) for n in a['sha256'] if (c.ROOT/n).is_relative_to(folder)}|{path}=={p for p in folder.rglob('*') if p.is_file()}
        archives[folder.name]=len(a['sha256'])
    ext=arc['external_sha256']
    for n,h in ext.items():
        path=c.old.MODEL/n;g.allowed.add(path);c.checked(path,h)
    g.allowed.add(c.old.MODEL);g.allowed.add(c.old.CACHE)
    assert {p.relative_to(c.old.MODEL).as_posix() for p in c.old.MODEL.rglob('*') if p.is_file()}==set(ext)
    for n,h in arc['parents'].items():
        p=c.ROOT/n;g.allowed.add(p);c.checked(p,h)
    hist=history();assert hist==arc['historical']
    ports=arc['ports_free'];assert not pid_list() and not any(port_open(p) for p in ports)
    w=c.read(o/'weights_freeze.json')
    for n,h in w['binding']['sources'].items():c.checked(c.HERE/n,h)
    for r in w['heads'].values():c.checked(o/r['name'],r['sha256'])
    for v,h in w['oof'].items():c.checked(o/f'oof_{v}.json',h)
    c.checked(o/'oof_bias_check_d2train.json',w['bias'])
    cal=None
    if w['passed']:
        f=c.read(o/'quantile_freeze.json');c.checked(o/'weights_freeze.json',f['weights_freeze'])
        cal=c.read(c.checked(o/'conformal_cal_d2cal.json',f['calibration']))
    evaluated=bool(cal and cal['passed'])
    gates={};g6legacy=None
    if evaluated:
        stamp=c.read(o/'val_started.json');assert stamp['quantile_freeze']==c.sha(o/'quantile_freeze.json')
        c.checked(c.HERE/'eval_stage2_u3b_1_v1.py',stamp['source'])
        s,ch,gr,t=[c.read(o/n) for n in ('eval_slit_v5_1_d2val.json','eval_work_chart_d2val.json','eval_g6_counterfactual.json','latency_fsm_states_u3b1.json')]
        assert all(r['binding']==stamp for r in (s,ch,gr,t))
        for v in c.VIEWS:
            gates[v+'_read']=s['summary'][v]['dual']['gates']
            timing=t['summary'][v];assert set(timing)=={'HOLD','READ_single','READ_dual','WORK'}
            gates[v+'_timing']={n:r['passed'] for n,r in timing.items()}
        gates['HD_work']=ch['summary']['hd']['all']['gates']
        gates['G6']={'registered_UNKNOWN_or_spanning':gr['passed']};g6legacy=gr['legacy_passed']
    else:
        assert not (o/'val_started.json').exists()
        gates['downstream']={'D2_val':'NOT_RUN','G6':'NOT_RUN','timing':'NOT_RUN'}
    gates['OOF']={v:v in w['heads'] for v in c.VIEWS}
    gates['calibration']={v:cal['summary'][v]['passed'] if cal else 'NOT_RUN' for v in c.VIEWS}
    regs={k:c.read(p) for k,p in (('main',c.REG),('learning',c.LEARN))}
    gates['regressions']={k:r['success'] for k,r in regs.items()}
    passed=evaluated and all(all(i is True for i in obj.values()) for obj in gates.values())
    c.put(o/'decision.json',dict(status='PASS' if passed else 'FAIL',all_registered_gates_passed=passed,gates=gates,
        historical_G6_numeric_pass=g6legacy,validation_runs=int(evaluated),corrected_reassessment=True,hard_stop=True,
        holdout_access=False,online_control=False,note='No change to earlier failures. OOF signed endpoint bias and engineering speedup are measured diagnostics, not a certification waiver.'))
    src=[*c.HERE.glob('s2u3b1_*.py'),c.HERE/'eval_stage2_u3b_1_v1.py',c.ROOT/'scripts/tests/test_stage2_u3b_1_v1.py']
    hs={c.key(p):c.sha(p) for p in [*src,c.PROTO,c.REG,c.COV,c.LEARN,*o.glob('*.json')]}
    assert all(b'\r' not in (c.ROOT/n).read_bytes() for n in hs)
    c.put(o/'delivery_manifest.json',dict(head=hist['head'],historical=hist,parent_sha256={c.key(p):h for p,h in c.PINS.items()},
        archives_verified=archives,old_external_verified=len(ext),frozen_backbone_sha256=c.read(c.PROTO)['weights'],
        sha256=hs,protocol=c.sha(c.PROTO),decision=c.sha(o/'decision.json'),validation_runs=int(evaluated),no_backbone_training=True,
        regressions={k:{n:r[n] for n in ('tests_run','success','errors','failures','skipped')} for k,r in regs.items()},
        ports_free=ports,residual_simulators=0,status='OFFLINE_HARD_STOP'))
    print('sealed',c.read(o/'decision.json'),c.sha(o/'delivery_manifest.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='seal':seal()
    elif sys.argv[1] in ('main','learning'):regress(sys.argv[1])
    else:raise ValueError('unknown phase')
