"""Apply the frozen v1 scorer to the v2 receipts, without simulation or model inference."""
from pathlib import Path
import runpy
import subprocess
import sys
import unittest

import numpy as np

import s2b_protocol_v2 as c
import s2b_score as old
from s2u3a_io_v1 import CAD,DLL,PINS as asset_pins


def regress(mode):
    g=c.start('regression')
    # Historical tests are allowed only these authenticated fixtures, never a data split.
    a1=c.read(c.A1)
    fixtures={CAD:asset_pins[CAD],DLL:asset_pins[DLL],c.MODELS.with_name('u3a_1')/'hits_v1.dll':a1['fast_kernel_sha256']}
    fixtures.update({c.MODELS/f'detector_v4_2_world_b_{v}.pt':a1['frozen_detector'][v] for v in ('main','hd')})
    for p,h in fixtures.items():g.allow.add(p);c.checked(p,h)
    if mode=='main':
        p=c.ROOT/'scripts/tests/run_regressions.py';sys.path.insert(0,str(p.parent));sys.argv=[str(p),'--out',str(c.REG)]
        runpy.run_path(str(p),run_name='__main__')
    else:
        loader=unittest.defaultTestLoader;suite=loader.discover(str(c.HERE),pattern='test_*.py')
        suite.addTests(loader.loadTestsFromName('s2u3b1_learning_tests'))
        sys.path.insert(0,str(c.ROOT/'scripts/tests'))
        for n in ('test_stage2_u3b_1_v1','test_stage2_s2b_m6a_v1','test_stage2_s2b_m6a_v2'):
            suite.addTests(loader.loadTestsFromName(n))
        def ids(s):return [n for x in s for n in ids(x)] if isinstance(s,unittest.TestSuite) else [s.id()]
        names=ids(suite);res=unittest.TextTestRunner(verbosity=1).run(suite)
        c.put(c.LEARN,dict(tests_run=res.testsRun,tests=names,success=res.wasSuccessful() and not res.skipped,
            failures=len(res.failures),errors=len(res.errors),skipped=len(res.skipped),
            details=[str(t)+': '+e for t,e in [*res.errors,*res.failures]]))
        if not c.read(c.LEARN)['success']:raise RuntimeError('offline learning regression failure')


def verify_history(g):
    from diag_stage2_world_b_bounds_v1 import history
    parent=c.read(c.PARENT);hist=history();assert hist==parent['historical']
    archives={}
    for folder in (c.D,c.D.with_name('s2u3a_v1'),c.A1.parent,c.D.with_name('s2u3b_v1'),c.B1.parent,c.PARENT.parent):
        p=folder/'delivery_manifest.json';manifest=c.read(p);hs=manifest['sha256']
        for n,h in hs.items():c.checked(c.ROOT/n,h)
        assert {c.ROOT/n for n in hs if (c.ROOT/n).is_relative_to(folder)}|{p}=={f for f in folder.rglob('*') if f.is_file()}
        archives[folder.name]=len(hs)
    for path,hs in ((c.v1.STORE,parent['external_sha256']),
                    (c.MODELS.with_name('u3b'),c.read(c.D.with_name('s2u3b_v1')/'delivery_manifest.json')['external_sha256'])):
        for n,h in hs.items():
            g.allow.add(path/n);c.checked(path/n,h)
    return hist,archives


def seal():
    from diag_stage2_world_b_bounds_v1 import pid_list
    from throughput_probe import port_open
    g=c.start('seal');p=c.read(c.PROTO);b=c.read(c.OUT/'live_started.json')
    assert p['gates']==c.read(c.v1.PROTO)['gates'] and p['jobs']==c.matrix() and b['protocol']==c.sha(c.PROTO)
    for n,h in b['sources'].items():c.checked(c.ROOT/n,h)
    results=[];external={};pids=[]
    for j in p['jobs']:
        folder=c.STORE/j['id'];rec=folder/'episode.json'
        if not rec.exists():continue
        r=c.read(rec);assert r['binding']==b and r['attempt']==1
        if r.get('observer_start'):assert r['observer_start']['synthetic_warmups']==5
        if 'pid' in r:pids.append(r['pid'])
        s=old.score(j,r,folder)
        # Preserve the native per-arm receipts and actual cumulative travel per completed or partial update.
        ledger={a:0. for a in r.get('graspers',[])};s['travel_after_update_m']=[]
        for update in r['updates']:
            for z in update['events']:
                if z['accepted']:ledger[z['arm']]+=z['step_m']
            s['travel_after_update_m'].append(ledger.copy())
        assert ledger==s['actual_m_per_arm']
        s.update(injection=r['injection'],pid=r.get('pid'),observer_start=r.get('observer_start'),rcm=r.get('rcm'),
            guard_calls=r.get('guard_calls'),mechanical_veto=r.get('mechanical_veto'),closures=r.get('closures'),
            episode_sha256=c.sha(rec))
        results.append(s)
        for f in folder.iterdir():external[f.relative_to(c.STORE).as_posix()]=c.sha(f)
    assert set(external)=={f.relative_to(c.STORE).as_posix() for f in c.STORE.rglob('*') if f.is_file()}
    all8=len(results)==8;by=lambda name:[r for r in results if r['job']['scenario']==name]
    observations=[f for r in results for f in r['frames'] if 'optical' in f]
    wall=old.profile([f['optical']['wall_ms'] for f in observations]);cuda=old.profile([f['optical']['cuda_ms'] for f in observations if f['optical']['cuda_ms'] is not None])
    gates=dict(isolation=all8 and all(r['integrity'] for r in results),mechanics=all8 and all(r['mechanics'] for r in results),
        nominal=len(by('nominal'))==4 and all(r['scenario_pass'] for r in by('nominal')),
        relax_large=len(by('relax_large'))==4 and all(r['scenario_pass'] for r in by('relax_large')),
        decision_latency=all8 and all(r['timing_pass'] for r in results) and wall['n']>0 and wall['p95']<=200)
    regs={k:c.read(path) for k,path in (('main',c.REG),('learning',c.LEARN))}
    assert any('test_stage2_s2b_m6a_v2' in n for n in regs['learning']['tests'])
    assert regs['main']['source_sha256'][c.key(c.TEST)]==c.sha(c.TEST)
    regression=all(r['success'] and not r['errors'] and not r['failures'] and not r['skipped'] for r in regs.values())
    assert not pid_list() and not any(port_open(i) for i in (c.PORT,c.PORT+20))
    hist,archives=verify_history(g)
    assert subprocess.check_output(['git','rev-parse','HEAD'],text=True,cwd=c.ROOT).strip()==c.HEAD
    c.put(c.OUT/'s2b_summary.json',dict(binding=b,episodes=results,decision_wall_ms=wall,cuda_forward_ms=cuda,
        shutter_to_reply_ms=old.profile([f['shutter_to_reply_ms'] for f in observations]),
        not_run=[j['id'] for j in p['jobs'] if not (c.STORE/j['id']/'episode.json').exists()],
        scope='Eight independent World B simulation development jobs; warmups are not measurements. Sensor synthesis and simulator wall clock reported separately.'))
    c.put(c.OUT/'decision.json',dict(status='PASS' if all(gates.values()) and regression else 'FAIL',
        gates=gates,regression=regression,attempted=len(results),simulator_pids_used=pids,retries=0,protocol=c.sha(c.PROTO),
        summary=c.sha(c.OUT/'s2b_summary.json'),S2C=False,holdout_access=False,hard_stop=True))
    hs={c.key(f):c.sha(f) for f in [*c.SOURCES,c.PROTO,c.REG,c.LEARN,c.COV,*c.OUT.glob('*.json')]}
    assert all(b'\r' not in (c.ROOT/n).read_bytes() for n in hs)
    c.put(c.OUT/'delivery_manifest.json',dict(status='S2B_V2_HARD_STOP',head=c.HEAD,parents={c.key(f):h for f,h in c.PINS.items()},
        historical=hist,archives_verified=archives,sha256=hs,external_root=c.STORE.as_posix(),external_sha256=external,
        simulator_pids=[],ports_free=[c.PORT,c.PORT+20],decision=c.sha(c.OUT/'decision.json')))
    print(c.read(c.OUT/'decision.json'),c.sha(c.OUT/'delivery_manifest.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='seal':seal()
    elif sys.argv[1] in ('main','learning'):regress(sys.argv[1])
    else:raise ValueError('unknown phase')
