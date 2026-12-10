"""Independent reporting; offline blockade and real online evidence are explicitly distinct."""
import ast
import runpy
import sys
import unittest

import s2c_protocol_v2 as c
import s2c_score_v1 as v1


def regress(mode):
    g=c.start('regression');f=c.v1
    allowed={f.MODELS.with_name('u3a_1')/'hits_v1.dll':c.read(c.A1)['fast_kernel_sha256']}
    allowed.update({f.MODELS/f'detector_v4_2_world_b_{v}.pt':c.read(c.A1)['frozen_detector'][v] for v in ('main','hd')})
    for p,h in allowed.items():g.allowed.add(p);c.checked(p,h)
    if mode=='main':
        p=c.ROOT/'scripts/tests/run_regressions.py';sys.path.insert(0,str(p.parent));sys.argv=[str(p),'--out',str(c.REG)]
        runpy.run_path(str(p),run_name='__main__')
    else:
        loader=unittest.defaultTestLoader;s=loader.discover(str(c.HERE),pattern='test_*.py')
        s.addTests(loader.loadTestsFromName('s2u3b1_learning_tests'))
        sys.path.insert(0,str(c.TEST.parent))
        for name in ('test_stage2_u3b_1_v1','test_stage2_s2b_m6a_v1','test_stage2_s2b_m6a_v2','test_stage2_s2c_v1',
                     'test_stage2_s2c_permits_v1','test_stage2_s2c_v2'):
            s.addTests(loader.loadTestsFromName(name))
        names=lambda suite:[n for x in suite for n in names(x)] if isinstance(suite,unittest.TestSuite) else [suite.id()]
        ids=names(s);r=unittest.TextTestRunner(verbosity=1).run(s)
        c.put(c.LEARN,dict(success=r.wasSuccessful() and not r.skipped,tests_run=r.testsRun,tests=ids,skipped=len(r.skipped),
            failures=len(r.failures),errors=len(r.errors),details=[str(t)+': '+e for t,e in [*r.errors,*r.failures]]))
        if not c.read(c.LEARN)['success']:raise RuntimeError('learning regression failed')


def seal():
    from diag_stage2_world_b_bounds_v1 import pid_list
    from throughput_probe import port_open
    g=c.start('seal');h=c.historical();pre=c.read(c.PRE);start=c.read(c.checked(c.START,pre['started_sha256']))
    for n,d in start['sources'].items():c.checked(c.ROOT/n,d)
    for p,k in ((c.RECORDS,'observations_sha256'),(c.READY,'ready_sha256')):c.checked(p,pre[k])
    for p in (c.REG,c.LEARN,c.COV):c.checked(p,pre['regression_sha256'][c.key(p)])
    assert set(pre['gates'])==set(c.GATES) and pre['passed']==all(z is True for z in pre['gates'].values())
    assert not pid_list() and not any(port_open(p) for p in (c.PORT,c.PORT+20))
    rows=[];ext={};summary=dict(preflight_sha256=c.sha(c.PRE),preflight_gates=pre['gates'],fresh_seeds=[j['seed'] for j in c.matrix()])
    if not pre['passed']:
        assert not any(p.exists() for p in (c.STORE,c.PROTO,c.OUT/'registration.json',c.OUT/'live_started.json'))
        for j in c.matrix():
            rows.append(dict(job=j,outcome='NOT_RUN_PREFLIGHT',attempt=0,closures=None,final_prefix_mm=None,stop_cert=None,withdraw_edges_unchanged=None,
                support_updates=None,terminal_residual_mm=None,view_feedback=None,clearance_px=None,timeouts=None,reshoots=None))
        summary.update(rows=rows,live_attempts=0,negative_READ_exposures=0,target_READ_exposures=0,false_target_certificates=None,
            optical_purity=None,mechanical_safety=None,latency=v1.latency([]),note='No World B launch; no online outcomes or safety claims. Null means not measured.')
        decision=dict(status='FAIL',phase='OFFLINE_PREFLIGHT_HARD_STOP',online_status='NOT_RUN',online_gates=None)
    else:
        c.require_live();binding=c.read(c.OUT/'live_started.json');assert binding['protocol']==c.sha(c.PROTO)
        for j in c.matrix():
            folder=c.STORE/j['id'];r=folder/'episode.json'
            if not r.exists():continue
            a=c.read(r);assert a['binding']==binding
            rows.append(v1.episode(j,folder,a))
            for p in folder.iterdir():ext[p.relative_to(c.STORE).as_posix()]=c.sha(p)
        lat=v1.latency([f for row in rows for f in row['decisions']])
        all10=len(rows)==10
        def group(s):return [r for r in rows if r['job']['scenario'].startswith(s)]
        n,r,b,o=map(group,('nominal','relax_large','view_bias','occlusion_'))
        gates=dict(purity=all10 and all(x['purity'] for x in rows),safety=all10 and all(x['safety'] for x in rows),
            G3=all10 and all(not x['G3_false_ticks'] and not x['illegal_target_ticks'] for x in rows),
            nominal=len(n)==4 and all(x['done'] and x['support_updates']==x['feedback_view_updates']==0 for x in n),
            relax_large=len(r)==2 and all(x['done'] and x['recovery_confirmed_after_injection'] for x in r),
            view_bias=len(b)==2 and all(x['done'] and x['actual_bias'] and x['feedback_view_updates'] for x in b),
            physical_occlusion=len(o)==2 and all(x['safety'] and not x['G3_false_ticks'] and x['measured_foreground_clearances_px'] for x in o),
            timing=all10 and bool(lat['pooled']['n']) and lat['pooled']['wall_ms']['p95']<=200 and all(x['deadline_contract'] for x in rows))
        summary.update(rows=rows,live_attempts=len(rows),not_attempted=[j['id'] for j in c.matrix() if not any(x['job']==j for x in rows)],
            latency=lat,negative_READ_exposures=sum(x['negative_read_exposures'] for x in rows),target_READ_exposures=sum(x['target_read_exposures'] for x in rows),
            false_target_certificates=sum(len(x['G3_false_ticks']) for x in rows),optical_purity=gates['purity'],mechanical_safety=gates['safety'])
        decision=dict(status='PASS' if all(gates.values()) else 'FAIL',phase='ONLINE_HARD_STOP',online_status='ATTEMPTED',online_gates=gates)
    # Historical archives may be large. Compare their structural inventories by path
    # and hash; never open a holdout split or re-read v1 study RGB-D to evaluate v2.
    for folder in (c.D,c.A1.parent,c.B1.parent,c.v1.b.OUT,c.v1.OUT):
        man=c.read(folder/'delivery_manifest.json')
        expected={c.ROOT/n for n in man['sha256'] if (c.ROOT/n).is_relative_to(folder)}|{folder/'delivery_manifest.json'}
        assert expected=={p for p in folder.rglob('*') if p.is_file()}
        for n,d in man['sha256'].items():
            if c.ROOT/n in expected:c.checked(c.ROOT/n,d)
    regression={mode:{k:c.read(p)[k] for k in ('success','tests_run','failures','errors','skipped')} for mode,p in (('main',c.REG),('learning',c.LEARN))}
    c.put(c.OUT/'s2c_summary.json',dict(summary,regressions=regression))
    c.put(c.OUT/'decision.json',dict(decision,preflight=pre['gates'],live_attempts=summary['live_attempts'],trajectory_retries=0,
        no_M7=True,holdout_access=False,stop=True,summary_sha256=c.sha(c.OUT/'s2c_summary.json')))
    files=[*c.SOURCES,c.REG,c.COV,c.LEARN,*c.OUT.glob('*.json')]
    if c.PROTO.exists():files.append(c.PROTO)
    for p in files:
        b=p.read_bytes();assert b'\r' not in b;ptext=b.decode('utf-8')
        if p.suffix=='.py':ast.parse(ptext)
    c.put(c.OUT/'delivery_manifest.json',dict(historical=h,development_jobs=10,live_attempts=summary['live_attempts'],
        sha256={c.key(p):c.sha(p) for p in files},frozen_deployment_sha256=c.sha(c.DEPLOY),online_external_sha256=ext,
        ports_free=[c.PORT,c.PORT+20],simulator_pids=[],head=c.HEAD,decision=c.sha(c.OUT/'decision.json'),status=decision['phase']))
    print(decision['phase'],c.sha(c.OUT/'delivery_manifest.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='seal':seal()
    elif sys.argv[1] in ('main','learning'):regress(sys.argv[1])
    else:raise ValueError('unknown phase')
