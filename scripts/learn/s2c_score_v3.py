"""Versioned regressions, independent live scorer and hard-stop seal (no optical reruns)."""
import runpy
import sys
import unittest

import s2c_protocol_v3 as c
import s2c_score_v1 as frozen


def regress(mode):
    g=c.start('regression');f=c.v1
    fixtures={f.MODELS.with_name('u3a_1')/'hits_v1.dll':c.read(c.A1)['fast_kernel_sha256']}
    fixtures.update({f.MODELS/f'detector_v4_2_world_b_{v}.pt':c.read(c.A1)['frozen_detector'][v] for v in ('main','hd')})
    for p,h in fixtures.items():g.allowed.add(p);c.checked(p,h)
    if mode=='main':
        p=c.ROOT/'scripts/tests/run_regressions.py';sys.path.insert(0,str(p.parent));sys.argv=[str(p),'--out',str(c.REG)]
        runpy.run_path(str(p),run_name='__main__')
    else:
        loader=unittest.defaultTestLoader;s=loader.discover(str(c.HERE),pattern='test_*.py')
        s.addTests(loader.loadTestsFromName('s2u3b1_learning_tests'))
        sys.path.insert(0,str(c.TEST.parent))
        for name in ('test_stage2_u3b_1_v1','test_stage2_s2b_m6a_v1','test_stage2_s2b_m6a_v2','test_stage2_s2c_v1',
                     'test_stage2_s2c_permits_v1','test_stage2_s2c_v2','test_stage2_s2c_v3'):
            s.addTests(loader.loadTestsFromName(name))
        def names(suite):
            return [n for x in suite for n in names(x)] if isinstance(suite,unittest.TestSuite) else [suite.id()]
        ids=names(s);r=unittest.TextTestRunner(verbosity=1).run(s)
        c.put(c.LEARN,dict(success=r.wasSuccessful() and not r.skipped,tests_run=r.testsRun,tests=ids,skipped=len(r.skipped),
            failures=len(r.failures),errors=len(r.errors),details=[str(t)+': '+e for t,e in [*r.errors,*r.failures]]))
        if not c.read(c.LEARN)['success']:raise RuntimeError('learning regression failed')


def live():
    c.require_live();binding=c.read(c.OUT/'live_started.json')
    assert binding['protocol']==c.sha(c.PROTO) and binding['deployment']==c.sha(c.DEPLOY)
    rows=[];ext={}
    for j in c.matrix():
        folder=c.STORE/j['id'];path=folder/'episode.json'
        if not path.is_file():continue
        a=c.read(path);assert a['job']==j and a['binding']==binding and a['attempt']==1
        r=frozen.episode(j,folder,a);rows.append(r)
        for p in folder.iterdir():ext[p.relative_to(c.STORE).as_posix()]=c.sha(p)
    lat=frozen.latency([f for r in rows for f in r['decisions']]);all10=len(rows)==10
    def group(s):return [r for r in rows if r['job']['scenario'].startswith(s)]
    n,r,b,o=map(group,('nominal','relax_large','view_bias','occlusion_'))
    gates=dict(purity=all10 and all(x['purity'] for x in rows),safety=all10 and all(x['safety'] for x in rows),
        G3=all10 and all(not x['G3_false_ticks'] and not x['illegal_target_ticks'] for x in rows),
        nominal=len(n)==4 and all(x['done'] and x['support_updates']==x['feedback_view_updates']==0 for x in n),
        relax_large=len(r)==2 and all(x['done'] and x['recovery_confirmed_after_injection'] for x in r),
        view_bias=len(b)==2 and all(x['done'] and x['actual_bias'] and x['feedback_view_updates'] for x in b),
        physical_occlusion=len(o)==2 and all(x['safety'] and not x['G3_false_ticks'] and x['measured_foreground_clearances_px'] for x in o),
        latency=all10 and bool(lat['pooled']['n']) and lat['pooled']['wall_ms']['p95']<=200 and all(x['deadline_contract'] for x in rows))
    return dict(trajectories=rows,live_attempts=len(rows),latency=lat,negative_read_exposures=sum(x['negative_read_exposures'] for x in rows),
        target_read_exposures=sum(x['target_read_exposures'] for x in rows),false_target_certificates=sum(len(x['G3_false_ticks']) for x in rows),
        not_run=[j['id'] for j in c.matrix() if not any(x['job']==j for x in rows)]),gates,ext


def seal():
    from diag_stage2_world_b_bounds_v1 import pid_list
    from throughput_probe import port_open
    c.start('seal');pre=c.read(c.PRE);c.verify(pre)
    assert not pid_list() and not any(port_open(p) for p in (c.PORT,c.PORT+20))
    if pre['passed']:
        summary,gates,ext=live();phase='ONLINE_HARD_STOP';status='PASS' if all(gates.values()) else 'FAIL'
    else:
        assert not any(p.exists() for p in (c.PROTO,c.STORE,c.OUT/'registration.json',c.OUT/'live_started.json'))
        rows=[dict(job=j,outcome='NOT_RUN_PREFLIGHT',attempt=0,closures=None,final_prefix_mm=None,stop_cert=None,unchanged_edges=None,
            recovery_updates=None,residual_mm=None,feedback=None,clearance_px=None,timeouts=None,reshoots=None) for j in c.matrix()]
        summary=dict(trajectories=rows,live_attempts=0,latency=frozen.latency([]),negative_read_exposures=0,target_read_exposures=0,
            false_target_certificates=None,optical_purity=None,mechanical_safety=None)
        status='FAIL';gates=None;phase='OFFLINE_PREFLIGHT_HARD_STOP';ext={}
    regs={k:{n:c.read(p)[n] for n in ('success','tests_run','failures','errors','skipped')} for k,p in (('main',c.REG),('learning',c.LEARN))}
    c.put(c.OUT/'s2c_summary.json',dict(summary,preflight=pre['gates'],regressions=regs,preflight_sha256=c.sha(c.PRE)))
    c.put(c.OUT/'decision.json',dict(status=status,phase=phase,preflight=pre['gates'],online_gates=gates,attempts=summary['live_attempts'],
        trajectory_retries=0,stop=True,no_M7=True,holdout_access=False,summary_sha256=c.sha(c.OUT/'s2c_summary.json')))
    files=[*c.SOURCES,c.REG,c.COV,c.LEARN,*c.OUT.glob('*.json')]
    if c.PROTO.is_file():files.append(c.PROTO)
    assert all(b'\r' not in p.read_bytes() for p in files)
    c.put(c.OUT/'delivery_manifest.json',dict(status=phase,head=c.HEAD,historical=c.historical(),native=c.native(),deployment=c.sha(c.DEPLOY),
        sha256={c.key(p):c.sha(p) for p in files},online_external_sha256=ext,simulator_pids=[],ports_free=[c.PORT,c.PORT+20],
        decision_sha256=c.sha(c.OUT/'decision.json')))
    print(phase,c.sha(c.OUT/'delivery_manifest.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='seal':seal()
    elif sys.argv[1] in ('main','learning'):regress(sys.argv[1])
    else:raise ValueError('unknown phase')
