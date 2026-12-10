"""Versioned S2-A4.1 entry. Never launch a simulator, train, or write any prior report."""
from collections import Counter
import runpy
import subprocess
import sys
import unittest

import s2a4_1_io as io


def learn():
    target=io.OUT/'learning_tests.json'
    assert not target.exists()
    def ids(t):
        return [s for n in t for s in ids(n)] if isinstance(t,unittest.TestSuite) else [t.id()]
    suite=unittest.defaultTestLoader.discover(str(io.HERE),pattern='test_*.py');names=ids(suite)
    r=unittest.TextTestRunner(verbosity=1).run(suite)
    passed=r.wasSuccessful() and not r.skipped and r.testsRun==len(names)
    io.put(target,dict(success=passed,tests_run=r.testsRun,tests=names,counts=Counter(s.split('.')[0] for s in names),
        failures=len(r.failures),errors=len(r.errors),skipped=len(r.skipped),details=[str(t)+': '+e for t,e in [*r.errors,*r.failures]]))
    assert passed


def seal(reg):
    get=lambda n:io.read(io.OUT/n)
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=io.ROOT).decode().strip()==reg['protocol']['head']
    assert io.history(reg['protocol'])==reg['historical_files']
    for n,h in reg['input_sha256'].items():
        io.checked(io.ROOT/n,h)
    h=get('hold_screen.json');m=get('m6_screen.json');c=get('controls.json');l=get('latency.json')
    assert h['optical_sha256']==io.sha(io.OUT/'hold_optical.json') and m['optical_sha256']==io.sha(io.OUT/'m6_optical.json')
    assert len(c['real'])==62 and len(c['synthetic'])==6
    controls={}
    for name,fs in (('real',c['real']),('synthetic',c['synthetic'])):
        controls[name]=dict(n=len(fs),rejected=sum(all(f[k]['action']=='missing' and f[k]['e_out_mm'] is None for k in ('standalone','paired')) for f in fs),
            any_pull=sum(any(f[k]['action']=='would_pull' for k in ('standalone','paired')) for f in fs))
    controls['real_role']=Counter(f['role'] for f in c['real'])
    controls['valid_references']=c['established_reference_available']
    control_pass=c['passed'] and all(controls[k]['n']==controls[k]['rejected'] for k in ('real','synthetic'))
    timings={}
    for v,r in l['cameras'].items():
        fixtures=set(tuple(i) for i in r['fixtures']);confirmed=set(tuple(q['id']) for q in r['checked'] if q['joint'])
        assert fixtures<=confirmed and len(fixtures)==min(8,r['joint_eligible']) and len(confirmed)==r['joint_eligible']
        tim=dict(closed=r['closed_nonreference'],outer=r['outer_eligible'],joint=r['joint_eligible'],unique_stimuli=len(fixtures),
            multi_stimulus=r['multi_stimulus'],fixtures=r['fixtures'],modes={})
        for mode,rec in r['modes'].items():
            if rec['n']:
                rr=get(f'latency_{v}_{mode}.json')['rows']
                assert rec['warmups']==20 and len(rr)==rec['n']==200 and all(a['joint_success'] for a in rr)
                assert set(tuple(a['id']) for a in rr)==fixtures and all(tuple(a['id'])==tuple(r['fixtures'][j%len(fixtures)]) for j,a in enumerate(rr))
                tim['modes'][mode]=dict(algo_total_ms=rec['fields']['algo_total_ms'],sensor_sim_ms=rec['fields']['sensor_sim_ms'],budgets_ms=rec['budgets_ms'])
            else:
                assert not fixtures
                tim['modes'][mode]=rec
        timings[v]=tim
    main=io.read(io.REG);learned=get('learning_tests.json')
    assert main['success'] and learned['success'] and not any(main[k] or learned[k] for k in ('errors','failures','skipped'))
    regression=dict(main=main['tests_run'],learning=learned['tests_run'],specific=learned['counts']['test_s2a4_outboard_v1_1'])
    assert regression['specific']>=4
    gates=dict(hold_by_view={v:s['passed'] for v,s in h['summary'].items()},
        m6_by_appearance={k:all(d['passed'] for d in z.values()) for k,z in m['gates'].items()},
        negative_controls=control_pass,multistimulus_by_view={v:r['multi_stimulus'] for v,r in timings.items()})
    io.put(io.OUT/'summary.json',dict(stage='S2-A4.1',hard_stop='OFFLINE_ONLY',S2B_authorized=False,
        protocol_sha256=reg['protocol_sha256'],weights=reg['weights'],development_gates=gates,hold=h['summary'],
        m6=m['gates'],m6_reference_error_px=m['same_immutable_heads_reference_2d_px'],controls=controls,
        timings=timings,regressions=regression,parent_outputs_unchanged=len(reg['historical_files']),
        limitations='HOLD is outside gradient fitting, reused for development. This is not measured force, independent certification, or online traction. No CoordConv diagnosis is causal here.'))
    hashes={io.key(p):io.sha(p) for p in (*sorted(io.OUT.glob('*.json')),io.REG,io.COV,io.PROTO)}|io.sources()
    assert all(b'\r' not in (io.ROOT/n).read_bytes() for n in hashes)
    io.put(io.OUT/'delivery_sha256.json',dict(sha256=hashes,weights=reg['weights'],baseline=reg['protocol']['head'],
        parent_delivery=reg['protocol']['parent_delivery'],parent_diag=reg['diagnostic_sha256'],stop='OFFLINE_ONLY'))


def main():
    mode=sys.argv[1];g,reg=io.start(mode)
    if mode=='regression':
        assert not io.REG.exists() and not io.COV.exists()
        p=io.ROOT/'scripts/tests/run_regressions.py'
        sys.argv=[str(p),'--out',str(io.REG)];sys.path[0]=str(p.parent);runpy.run_path(str(p),run_name='__main__')
    elif mode=='learn':
        learn()
    elif mode=='screen':
        import s2a4_1_study
        s2a4_1_study.main(g,reg)
    elif mode=='latency':
        import s2a4_1_latency
        s2a4_1_latency.main(g,reg)
    elif mode=='seal':
        seal(reg)
    else:
        raise ValueError(mode)


if __name__=='__main__':
    main()
