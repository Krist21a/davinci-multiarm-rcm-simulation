"""Data-free regression runner and write-once integrity ledger. No release operation."""
from collections import Counter
from pathlib import Path
import runpy
import subprocess
import sys
import unittest

import s2a4_io as io


def regression():
    g,_=io.roots('regression')
    if io.REG.exists() or io.COV.exists():
        raise FileExistsError('version reserved')
    g.writes.update((io.SAFETY,io.REG,io.COV))
    f=io.ROOT/'scripts/tests/run_regressions.py';sys.argv=[str(f),'--out',str(io.REG)];sys.path[0]=str(f.parent)
    runpy.run_path(str(f),run_name='__main__')


def learn():
    io.roots('learn')
    target=io.OUT/'learning_tests.json'
    if target.exists():
        raise FileExistsError(target)
    def ids(t):
        return [s for n in t for s in ids(n)] if isinstance(t,unittest.TestSuite) else [t.id()]
    suite=unittest.defaultTestLoader.discover(str(io.HERE),pattern='test_*.py');names=ids(suite)
    r=unittest.TextTestRunner(verbosity=2).run(suite)
    success=r.wasSuccessful() and not r.skipped and r.testsRun==len(names)
    io.put(target,dict(success=success,tests_run=r.testsRun,counts=Counter(s.split('.')[0] for s in names),tests=names,
        skipped=len(r.skipped),errors=len(r.errors),failures=len(r.failures),details=[str(t)+': '+e for t,e in [*r.errors,*r.failures]]))
    if not success:
        raise RuntimeError('learning regression failed')


def seal():
    g,reg=io.roots('seal');get=lambda n:io.read(io.OUT/n)
    ev=get('evaluation_registration.json');fit=get('fit.json');cache=get('cache.json')
    for n,h in (reg['frozen_sha256']|ev['inputs']|ev['source_sha256']).items():
        p=io.ROOT/n;g.allow.add(p);io.checked(p,h)
    io.old_delivery()
    assert fit['cache_sha256']==io.sha(io.OUT/'cache.json') and fit['fit']==sorted(io.FIT) and len(fit['fit'])==304
    assert set(reg['hold_ids'])==io.HOLD and not set(fit['fit'])&io.HOLD
    assert {r['ep'] for r in cache['records']}==io.FIT
    for w in fit['weights'].values():
        p=Path(w['file']);g.allow.add(p);io.checked(p,w['sha256'])
    for record in cache['records']:
        for v in ('main','hd'):
            e=record['views'][v];p=io.CACHE/e['file'];g.allow.add(p);io.checked(p,e['sha256'])
    ms=get('m6_screen.json');h=get('hold_screen.json');ctrl=get('controls.json');lat=get('latency.json')
    main=io.read(io.REG);tests=get('learning_tests.json');timing={}
    for v,r in lat['cameras'].items():
        timing[v]=dict(eligible=r['joint_eligible'],eligible_closed=r['joint_closed'],outboard_eligible=r['outer_eligible'],
            eligible_pool=r['nonreference'],outboard_gpu_only=r['forward_gpu_only']['fields'],schedules={})
        for mode,s in r['modes'].items():
            if s['n']:
                rows=get(f'latency_{v}_{mode}.json')['rows']
                assert r['joint_eligible']>0 and len(rows)==s['n']==200 and s['warmups']==20
                assert all(f['joint_success'] and f['outer']['usable'] and f['outer']['pair'] and len(f['outer']['rows'])>=3 for f in rows)
                timing[v]['schedules'][mode]=dict(algo_total_ms=s['fields']['algo_total_ms'],budgets=s['budgets_ms'])
            else:
                assert r['joint_eligible']==0
                timing[v]['schedules'][mode]=s
    assert len(ctrl['real'])==62 and all(s['all']['ref_n']==16 for s in h['summary'].values())
    brief={}
    for c,appear in ms['cases'].items():
        brief[c]={label:[dict(tick=f['tick'],reading=f['reading'],matched_truth=f['score']['selected'],
            diagnostic_1_14_all_rows_mm=f['score']['diagnostic_all_rows']['(1, 14)']['median_deficit_mm']) for f in rows] for label,rows in appear.items()}
    eval_gates=dict(m6_primary=all(x['pass'] for x in ms['gates']['twin'].values()),
        usable_nominal_no_false_pulls=all(s['all']['nominal_n']>0 and s['all']['nominal_usable']>=.9*s['all']['nominal_n'] and
                                         s['all']['nominal_false_pull']==0 for s in h['summary'].values()),
        negative_controls=ctrl['passed'],forward_gpu_20ms=all(t['forward_gpu_only']['p95_within_20ms'] for t in lat['cameras'].values()))
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=io.ROOT).decode().strip()==reg['protocol']['baseline']
    io.put(io.OUT/'summary.json',dict(stop='S2-A4_OFFLINE',S2B_authorized=False,development_gates=eval_gates,
        fit=dict(episodes=304,holdout=16,heldout_gradients=0,epochs=16,pairs_per_epoch=cache['frame_pairs_per_epoch'],weights=fit['weights']),
        m6_gate=ms['gates'],m6=brief,hold=h['summary'],controls=dict(real_n=len(ctrl['real']),synthetic_n=len(ctrl['synthetic']),
        real_fit_exposures=sum(f['raw_seen_in_fit'] for f in ctrl['real']),real_holdout_exposures=sum(f['role']=='HOLD' for f in ctrl['real']),
        real_finite=sum(any(f[k]['e_out_mm'] is not None for k in ('standalone','paired')) for f in ctrl['real']),
        synthetic_finite=sum(any(f[k]['e_out_mm'] is not None for k in ('standalone','paired')) for f in ctrl['synthetic']),
        valid_reference_by_view=ctrl['established_reference_available'],refused=ctrl['refused']),timing=timing,
        regression=dict(main=main['tests_run'],main_pass=main['success'],learn=tests['tests_run'],learn_pass=tests['success'],specific=tests['counts']['test_s2a4_outboard']),
        scope='No online command. Missing/dispersion never count as successful regulation. Structural truth only for training/archived fixture construction/separate scoring. Reused development M6 and previously examined HOLD are not independent final certification.'))
    hashes={io.key(p):io.sha(p) for p in [*sorted(io.OUT.glob('*.json')),io.REG,io.COV,io.PROTO]}|ev['source_sha256']
    assert all(b'\r' not in (io.ROOT/n).read_bytes() for n in hashes)
    io.put(io.OUT/'delivery_sha256.json',dict(sha256=hashes,weights=fit['weights'],train_input_manifest=io.sha(io.OUT/'registration.json'),
        prepared_cache_bound_by=fit['cache_sha256'],parents=reg['protocol']['parents'],baseline=reg['protocol']['baseline'],stop='S2-A4 offline only'))


if __name__=='__main__':
    {'regression':regression,'learn':learn,'seal':seal}[sys.argv[1]]()
