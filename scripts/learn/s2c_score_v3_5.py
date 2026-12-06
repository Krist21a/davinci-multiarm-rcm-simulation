"""Independent v3.5 regression/episode evidence; do not use scorer records in control."""
import sys
import unittest

import s2c_protocol_v3_5 as c
import s2c_score_v3 as original
import s2c_episode_score_v3_5 as scoring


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
                 'test_stage2_s2c_permits_v1','test_stage2_s2c_v2','test_stage2_s2c_v3','test_stage2_s2c_v3_2','test_stage2_s2c_v3_3','test_stage2_s2c_v3_4','test_stage2_s2c_v3_5'):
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
    if summary['latency']['pooled']['n']:
        gates['latency'] &= summary['latency']['pooled']['ready_to_reply_ms']['p95']<=200
    for row in summary['trajectories']:
        events=row['events']
        row['target_certificate_widths_mm']=[e['interval_mm'][1]-e['interval_mm'][0] for e in events if e['kind']=='review' and e['status']=='TARGET_CERT']
        fixture=next((e for e in events if e['kind']=='fixture_checkpoint'),None)
        recovered=[e['tick'] for e in events if fixture and e['world_tick']>=fixture['world_tick'] and
            e['kind']=='support' and e['transition']=='COMPLETE']
        if row['recovery_confirmed_after_injection'] and recovered:
            check=next(f for f in row['decisions'] if f['tick']==recovered[0] and f['state']=='HOLD')
            pairs=check['offline_outer_gaps']
            row['recovered_residual_mm']=max(abs(v['median_mm']) for v in pairs.values())
        else:row['recovered_residual_mm']=None
    return summary,gates,ext


def seal():
    from diag_stage2_world_b_bounds_v1 import pid_list
    from throughput_probe import port_open
    c.start('seal');pre=c.read(c.PRE);c.verify(pre)
    assert not pid_list() and not any(port_open(i) for i in (c.PORT,c.PORT+20))
    if pre['passed']:
        summary,gates,ext=live()
        status='PASS' if all(gates.values()) else 'FAIL'
        phase='ONLINE_COMPLETE' if status=='PASS' else 'ONLINE_HARD_STOP'
    else:
        assert not any(p.exists() for p in (c.PROTO,c.STORE,c.OUT/'registration.json',c.OUT/'live_started.json'))
        rows=[dict(job=j,outcome='NOT_RUN_PREFLIGHT',attempt=0,closures=None,final_prefix_mm=None,stop_cert=None,
            target_certificate_widths_mm=None,withdrawal_edges_unchanged=None,support_updates=None,recovered_residual_mm=None,
            feedback_view_updates=None,measured_foreground_clearances_px=None,read_unknown_reshoots=None,
            work_missing_reshoots=None,timeouts=None,reshoots=None) for j in c.matrix()]
        summary=dict(trajectories=rows,live_attempts=0,latency=scoring.latency([]),negative_read_exposures=0,
            target_read_exposures=0,false_target_certificates=None,optical_purity=None,mechanical_safety=None)
        status='FAIL';phase='OFFLINE_PREFLIGHT_HARD_STOP';gates=None;ext={}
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
    else:regress(sys.argv[1])
