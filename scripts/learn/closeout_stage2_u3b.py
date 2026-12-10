"""Literal gate accounting, including a failed upstream calibration with unspent D2_val."""
from pathlib import Path
import runpy
import sys
import unittest

import s2u3b_protocol as c


def regress(mode):
    g=c.start('regression')
    g.allowed.update(c.io.MODELS/f'detector_v4_2_world_b_{v}.pt' for v in c.VIEWS)
    g.allowed.add(c.io.MODELS.with_name('u3a_1')/'hits_v1.dll')
    if mode=='main':
        p=c.ROOT/'scripts/tests/run_regressions.py';sys.path.insert(0,str(p.parent));sys.argv=[str(p),'--out',str(c.REG)]
        runpy.run_path(str(p),run_name='__main__')
    else:
        suite=unittest.defaultTestLoader.discover(str(c.HERE),pattern='test_*.py')
        def ids(s):return [n for x in s for n in ids(x)] if isinstance(s,unittest.TestSuite) else [s.id()]
        names=ids(suite);r=unittest.TextTestRunner(verbosity=1).run(suite)
        c.put(c.LEARN,dict(success=r.wasSuccessful() and not r.skipped,tests_run=r.testsRun,tests=names,
            errors=len(r.errors),failures=len(r.failures),skipped=len(r.skipped),details=[str(t)+': '+e for t,e in [*r.errors,*r.failures]]))
        if not c.read(c.LEARN)['success']:raise RuntimeError('learning regressions failed')


def seal():
    from diag_stage2_world_b_bounds_v1 import history,pid_list
    from throughput_probe import port_open
    g=c.start('seal');o=c.OUT
    archive={}
    for folder,h in ((c.D,c.PINS[c.D/'delivery_manifest.json']),(c.io.OUT,c.read(c.A1/'delivery_manifest.json')['original_delivery']),
                     (c.A1,c.PINS[c.A1/'delivery_manifest.json'])):
        p=folder/'delivery_manifest.json';hs=c.read(c.checked(p,h))['sha256']
        files={(c.ROOT/n) for n in hs if (c.ROOT/n).is_relative_to(folder)}|{p}
        assert files=={f for f in folder.rglob('*') if f.is_file()}
        for n,digest in hs.items():c.checked(c.ROOT/n,digest)
        archive[folder.name]=len(hs)
    hist=history();assert hist==c.read(c.A1/'delivery_manifest.json')['historical']
    for p,h in c.G6P.items():c.checked(p,h)
    a1=c.read(c.A1/'delivery_manifest.json')
    fixed={}
    for v in c.VIEWS:
        fixed[c.io.MODELS/f'detector_v4_2_world_b_{v}.pt']=a1['frozen_detector'][v]
        fixed[c.io.MODELS.with_name('u3a_1')/f'outboard_v2_1_{v}.pt']=a1['weights'][v]
    fixed[c.io.MODELS.with_name('u3a_1')/'hits_v1.dll']=a1['fast_kernel_sha256']
    for p,h in fixed.items():g.allowed.add(p);c.checked(p,h)
    assert not pid_list()
    ports=[base+j+d for base in (25010,25110) for j in range(4) for d in (0,20)]
    assert not any(port_open(p) for p in ports)
    freeze=c.read(o/'weights_freeze.json');cal=None
    if freeze['passed']:
        cal=c.read(o/'conformal_cal_d2cal.json');assert cal['weights_freeze_sha256']==c.sha(o/'weights_freeze.json')
    names=['eval_slit_v5_d2val.json','eval_work_chart_d2val.json','eval_g6_counterfactual.json','latency_fsm_states_u3b.json']
    evaluated=cal is not None and cal['passed']
    if evaluated:
        slit,chart,gr,lat=[c.read(o/n) for n in names];stamp=c.read(o/'val_started.json')
        assert all(r['binding']==stamp for r in (slit,chart,gr,lat)) and stamp['calibration']==c.sha(o/'conformal_cal_d2cal.json')
        gates={v:slit['summary'][v]['dual']['gates'] for v in c.VIEWS}
        gates.update(HD_work_chart=chart['summary']['hd']['gates'],G6={'pass':gr['passed']})
        for v in c.VIEWS:
            gs=lat['summary'][v];assert set(gs)=={'READ_single','READ_dual','WORK','HOLD'}
            gates[v+'_timing']={n:z['passed'] for n,z in gs.items()}
    else:
        assert not (o/'val_started.json').exists() and not any((o/n).exists() for n in names)
        reason='INSUFFICIENT_CALIBRATION_TRAJECTORIES' if cal else 'INSUFFICIENT_OOF_SUPPORT'
        for n in names:c.put(o/n,dict(status='NOT_RUN',reason=reason,upstream='conformal_cal_d2cal.json' if cal else 'weights_freeze.json',
            measured=False,note='No use of D2_val, no fabricated metric. G6 and FSM acceptance also not exercised.'))
        gates={'downstream':dict(D2_val='NOT_RUN',G6='NOT_RUN',FSM='NOT_RUN')}
    gates['calibration']={v:(cal['summary'][v]['passed'] if cal else 'NOT_RUN') for v in c.VIEWS}
    gates['OOF']={v:v in freeze['heads'] for v in c.VIEWS}
    regs={k:c.read(p) for k,p in [('main',c.REG),('learning',c.LEARN)]}
    gates['regressions']={k:r['success'] for k,r in regs.items()}
    passed=evaluated and all(all(i is True for i in gs.values()) for gs in gates.values())
    c.put(o/'decision.json',dict(status='PASS' if passed else 'FAIL',gates=gates,val_runs=int(evaluated),hard_stop=True,
        protocol_sha256=c.sha(c.PROTO),all_requested_passed=passed,holdout_access=False,online_control=False))
    src=[*c.HERE.glob('*u3b*.py'),c.ROOT/'scripts/tests/test_stage2_u3b_v1.py']
    hs={c.key(p):c.sha(p) for p in [*src,c.PROTO,c.REG,c.COV,c.LEARN,*o.glob('*.json')]}
    assert all(b'\r' not in (c.ROOT/n).read_bytes() for n in hs)
    weights=c.read(o/'backbones.json')['weights'];ext={rec['name']:rec['sha256'] for fits in weights.values() for rec in fits.values()}
    ext.update({r['name']:r['sha256'] for r in freeze['heads'].values()})
    for r in c.read(o/'train_cache.json')['rows']:
        for f in r['views'].values():ext['train_cache/'+f['name']]=f['sha256']
    for n,h in ext.items():c.checked(c.MODEL/n,h)
    assert {p.relative_to(c.MODEL).as_posix() for p in c.MODEL.rglob('*') if p.is_file()}==set(ext)
    c.put(o/'delivery_manifest.json',dict(head=hist['head'],historical=hist,parents={c.key(p):h for p,h in (c.PINS|c.G6P|fixed).items()},
        archive_entries_verified=archive,sha256=hs,model_root=c.MODEL.as_posix(),external_sha256=ext,
        protocol=c.sha(c.PROTO),decision=c.sha(o/'decision.json'),status='OFFLINE_HARD_STOP',ports_free=ports,simulator_pids=[],
        validation_runs=int(evaluated),previous_u3a1_fail_unchanged=True))
    print('sealed',c.read(o/'decision.json'),c.sha(o/'delivery_manifest.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='seal':seal()
    elif sys.argv[1] in ('main','learning'):regress(sys.argv[1])
    else:raise ValueError('unknown phase')
