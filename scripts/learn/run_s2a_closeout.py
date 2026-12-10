"""Data-free regression entries and hash sealing for offline S2-A, never a release."""
from collections import Counter, defaultdict
import os
from pathlib import Path
import runpy
from statistics import median
import subprocess
import sys
import unittest

import s2a_inventory as inv

SAFETY=inv.ROOT/'validation/safety'
REG=SAFETY/'regressions_markerless_stage2_s2a_v1.json'
COV=SAFETY/'fsm_unit_coverage_markerless_stage2_s2a_v1.json'
UNIT=inv.OUT/'unit_tests.json'


def guard(event,args):
    if event not in ('open','os.scandir','os.listdir','os.mkdir','os.rename','os.remove','os.rmdir','os.truncate','os.link','os.symlink'):
        return
    for arg in args[:2 if event in ('os.rename','os.link','os.symlink') else 1]:
        if not isinstance(arg,(str,bytes,os.PathLike)):
            continue
        p=Path(os.path.abspath(os.fsdecode(arg)));parts={s.lower() for s in p.parts}
        if (parts&{'d_cal','d_val','d_train'} or p.is_relative_to(inv.STORE)
                or any('h1_holdout' in s or s.startswith(('s1b_calibration','stage1_eval_dval','s1c_eval_dcal')) for s in parts)):
            raise PermissionError('no development or holdout data in unit regressions')
        write=event not in ('open','os.listdir','os.scandir') or event=='open' and args[2]&(
            os.O_CREAT|os.O_TRUNC|os.O_APPEND|os.O_WRONLY|os.O_RDWR)
        if write and p.is_relative_to(inv.ROOT) and not (
                event=='os.mkdir' and p==SAFETY or event=='open' and p in (REG,COV,UNIT)):
            raise PermissionError('historical evidence is read-only')


def regression():
    sys.addaudithook(guard)
    if REG.exists() or COV.exists():
        raise FileExistsError('regression outputs reserved')
    runner=inv.ROOT/'scripts/tests/run_regressions.py'
    sys.argv=[str(runner),'--out',str(REG)]
    sys.path[0]=str(runner.parent)
    runpy.run_path(str(runner),run_name='__main__')


def unit():
    sys.addaudithook(guard)
    if UNIT.exists():
        raise FileExistsError(UNIT)
    suite=unittest.defaultTestLoader.loadTestsFromName('test_s2a_optics')

    def flatten(t):
        if isinstance(t,unittest.TestSuite):
            return [n for child in t for n in flatten(child)]
        return [t.id()]

    ids=flatten(suite)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    ok=result.wasSuccessful() and not result.skipped and len(ids)==result.testsRun==9
    inv.put(UNIT,dict(success=ok,tests_run=result.testsRun,test_ids=ids,errors=len(result.errors),
                     failures=len(result.failures),skips=len(result.skipped),
                     test_sha256=inv.sha(inv.HERE/'test_s2a_optics.py')))
    if not ok:
        raise RuntimeError('S2-A tests failed')


def summary():
    out=inv.OUT
    get=lambda n:inv.read(out/n)
    lat=get('latency.json');pre=get('registration.json');fr=get('train_frames.json')['records']
    active=get('changed_view_probe.json')['runs']
    station=get('relax_and_views.json')['cases'];win=get('residuals.json');train=get('train_summary.json')
    blanks=get('controls_g6.json');main=inv.read(REG);tests=inv.read(UNIT)
    assert main['success'] and not main['errors'] and not main['failures'] and not main['skipped'] and tests['success']
    assert len(lat['cells'])==16 and all(x['n']==200 and x['warmup']==20 for x in lat['cells'].values())
    assert len(fr)==train['loaded_frames'] and len({f['ep'] for f in fr})==train['episodes']
    compact={}
    for k,c in lat['cells'].items():
        raw=get(k+'.json')['rows']
        assert len(raw)==200 and len({tuple(row['id']) for row in raw})==c['distinct']
        for t in (200,400):
            assert sum(row['ms']['total_wall_ms']>t for row in raw)==c['deadlines_ms'][str(t)]['missed']
        compact[k]=c['fields']['total_wall_ms']
    # Persist the descriptive, full-six-row aggregates from the measured frames rather than replaying them.
    by=defaultdict(list);all_window=defaultdict(list);prev={}
    for f in fr:
        ep=f['ep']
        if f['scenario']=='nominal' and not f['is_reference'] and f['closed']:
            for v,d in f['optical'].items():
                by[v,str(f['band'])].append(d)
        last=prev.get(ep)
        if last and 0<f['truth_mm']==last['truth_mm']:
            for k,a in f['reads'].items():
                other=last['reads'][k]
                if all(y['s_mm'] is not None and y['aperture'] for y in (a,other)):
                    all_window[k].append(dict(ep=ep,end=f['frame'],both_closed=last['closed'] and f['closed'],
                        single_error_mm=a['s_mm']-f['truth_mm'],fused_error_mm=(a['s_mm']+other['s_mm'])/2-f['truth_mm']))
        prev[ep]=f
    nominal=[]
    for (v,band),rows in sorted(by.items()):
        eligible=[x for x in rows if x['e_mm'] is not None]
        nominal.append(dict(view=v,guide_band_m=band,n=len(rows),complete=len(eligible),actions=Counter(r['action'] for r in rows),
            median_triplet_e_mm=median(r['e_mm'] for r in eligible) if eligible else None,
            median_triplet_MAD_mm=median(r['mad_mm'] for r in eligible) if eligible else None))
    descriptive={k:dict(n=len(rows),episodes=len({r['ep'] for r in rows}),both_closed=sum(r['both_closed'] for r in rows),
        single_abs_p50_mm=median(abs(r['single_error_mm']) for r in rows),
        fused_abs_p50_mm=median(abs(r['fused_error_mm']) for r in rows),rows=rows) for k,rows in all_window.items()}
    changes={d['run']:dict(pairs=len(d['changed_view_pairs'])//2,
        finite_stream_pairs=Counter(x['stream'] for x in d['changed_view_pairs'] if x['fused_error_mm'] is not None),
        repeated_images=sum(x['duplicate'] for x in d['records']),truth_mm=d['records'][-1]['truth_mm']) for d in active}
    assert all(not z['issued'] and not z['false'] for z in train['g3'].values()) and blanks['all_blank_pass']
    report=dict(id='markerless_stage2_s2a_offline_v1',status='STOP_AT_S2_A_NO_CONTROL_AUTHORITY',
        source_registration_sha256=inv.sha(out/'registration.json'),
        Q3='No new interval calibrated. Containment in [9,10] mm and zero false TARGET required; no standalone 0.50mm full-width gate.',
        g6=blanks['g6'],blank=blanks['blank'],timing_wall_ms=compact,latency_scope=lat['scope'],
        cell_pass_count_200ms=sum(c['p95']<=200 for c in compact.values()),
        cell_pass_count_400ms=sum(c['p95']<=400 for c in compact.values()),
        D_train=dict(episodes=train['episodes'],loaded_frames=len(fr),nominal_closed=nominal,g3=train['g3'],
                     all_same_ECM_pose_main_HD=train['all_twin_extrinsics_equal']),
        true_large_relax={k:dict(archived_event=d['historical_event'],post_two_bite_frame=d['pre_recovery_event'],
                               counts=d['sampled_work_actions']) for k,d in station.items()},
        temporal=dict(primary_counts=win['eligible_windows'],summary=win['summary'],
            supplementary_all_same_length_adjacent=descriptive,changed_view_probe=changes),
        limits=['No native jointly unprinted and marker-hidden archive of the 1.5 mm per-arm event; archived reconstruction is not an online validation.',
                'Full-width outboard node span (cols 0/23) is geometric ground truth for that definition, not the old contact-to-opposite-bank optical proxy.',
                '2560x1920 narrow images are rejected by frozen native_crop; parallax supplement uses actual supported HD changes. Counts include repeated v4/v5 archive prefixes.',
                'Repeated wall timing excludes capture, command and RPC. A 200 ms latency in a cell is not an online guarantee.',
                'Finite-window residuals are descriptive, not a theoretical lower bound or a calibrated tail radius. An empty stability stratum is not zero error.'],
        regression=dict(main=main['tests_run'],S2A=tests['tests_run'],skipped=0,errors=0,failures=0),
        exposure_policy='Only D_train and bound M6/G6 archive data; no access to Stage 1 D_cal/D_val/H1; no holdout generation, no simulator, no optimizer update or new control actions.',
        release_S2B=False,release_S2C=False,release_S2D=False)
    inv.put(out/'summary.json',report)
    frozen={**pre['source_sha256'],**pre['input_sha256'],**get('parallax_registration.json')['inputs']}
    for n,h in frozen.items():
        inv.checked(inv.ROOT/n,h)
    for filename,report in (('s2a_native_continuation.py','continuation.json'),
                            ('s2a_parallax_archive.py','parallax_registration.json')):
        inv.checked(inv.HERE/filename,get(report)['source_sha256'])
    sources={inv.key(p):inv.sha(p) for p in sorted(inv.HERE.glob('*s2a*.py'))}
    for p in (inv.P,REG,COV):
        sources[inv.key(p)]=inv.sha(p)
    results={inv.key(p):inv.sha(p) for p in sorted(out.glob('*.json'))}
    assert all(b'\r' not in (inv.ROOT/n).read_bytes() for n in {**sources,**results})
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=inv.ROOT).decode().strip()==pre['commit']
    inv.put(out/'delivery_sha256.json',dict(baseline=pre['commit'],source_and_regression_sha256=sources,
        output_sha256=results,frozen_inputs_reverified=len(frozen),stop='S2-A; no commit or release'))


if __name__=='__main__':
    {'regression':regression,'unit':unit,'seal':summary}[sys.argv[1]]()
