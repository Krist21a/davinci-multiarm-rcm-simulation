"""Versioned regression, learning tests and integrity closeout (no release or motion)."""
from collections import Counter
import runpy
import subprocess
import sys
import unittest

import s2a2_io as io


def regression():
    io.start('regression')
    if io.REG.exists() or io.COV.exists():
        raise FileExistsError('reserved safety evidence')
    p=io.old.ROOT/'scripts/tests/run_regressions.py'
    sys.argv=[str(p),'--out',str(io.REG)];sys.path[0]=str(p.parent)
    runpy.run_path(str(p),run_name='__main__')


def learn():
    io.start('unit')
    p=io.OUT/'learning_tests.json'
    if p.exists():
        raise FileExistsError(p)
    suite=unittest.defaultTestLoader.discover(str(io.old.HERE),pattern='test_*.py')
    def ids(t):
        return [s for item in t for s in ids(item)] if isinstance(t,unittest.TestSuite) else [t.id()]
    names=ids(suite)
    r=unittest.TextTestRunner(verbosity=2).run(suite)
    ok=r.wasSuccessful() and not r.skipped and r.testsRun==len(names)
    io.put(p,dict(success=ok,n=r.testsRun,failures=len(r.failures),errors=len(r.errors),skips=len(r.skipped),
        counts_by_module=Counter(n.split('.')[0] for n in names),tests=names,
        failed_details=[dict(test=str(t),detail=s) for t,s in [*r.failures,*r.errors]]))
    if not ok:
        raise RuntimeError('full learning suite failed')


def seal():
    reg=io.start('seal')
    m=io.read(io.OUT/'m6_screen.json');d=io.read(io.OUT/'train_screen.json')
    t=io.read(io.OUT/'latency.json');c=io.read(io.OUT/'cad_profile.json')
    u=io.read(io.OUT/'learning_tests.json');main=io.read(io.REG)
    assert len(t['cells'])==16 and len(c['rows'])==64
    timing={}
    for k,s in t['cells'].items():
        evidence=io.read(io.OUT/(k+'.json'));rows=evidence['rows']
        assert len(rows)==200 and evidence['warmups']==20 and len({tuple(r['id']) for r in rows})==8
        assert all(r['ms']['combined_ms']>=r['ms']['algo_total_ms']>=r['ms']['outer_ms'] for r in rows)
        for limit in (200,250,400):
            assert sum(r['ms']['algo_total_ms']>limit for r in rows)==s['budgets'][str(limit)]['missed']
        timing[k]=dict(algo_total_ms=s['fields']['algo_total_ms'],sensor_sim_ms=s['fields']['sensor_sim_ms'],
                       make_stream_rgbd_ms=s['fields']['make_stream_rgbd_ms'],historical_prepare_ms=s['historical_prepare'],
                       reconstructed_prepare_ms=s['fields']['reconstructed_prepare_ms'],same_draw_sensor_share=s['simulator_share_of_reconstructed_prepare'],
                       paired_historical_disposition_matches=s['old_joint_matches'],budgets=s['budgets'])
    assert len(d['records'])==166 and len(m['cases']['nominal'])==5 and len(m['cases']['relax_large'])==8
    for rows in m['cases'].values():
        assert all(f['palette']['after']==dict(ink_px=0,marker_colour_px=0) for f in rows)
    for n,h in reg['input_sha256'].items():
        io.checked(io.old.ROOT/n,h)
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=io.old.ROOT).decode().strip()==reg['protocol']['baseline']
    first=m['cases']['relax_large'][2]
    assert first['tick']==11
    decision=dict(stop='S2-A2 offline only',qualifies_for_online=False,release_S2B=False,
        proxy_screen_pass=bool(m['passed'] and d['passed'] and d['negatives']['passed']),
        m6=dict(gates=m['gates'],event=first,progression={name:[dict(tick=f['tick'],reason=f['contour']['reason'],
            reading=f['reading'],outer_truth3_mm=f['score']['outer']['median_last3_mm'],inner_truth3_mm=f['score']['inner']['median_last3_mm'])
            for f in fs[1:]] for name,fs in m['cases'].items()}),
        D_train=d['summary'],controls=dict(passed=d['negatives']['passed'],synthetic=d['negatives']['synthetic'],
            no_sheet_exposures=len(d['negatives']['no_sheet']),no_sheet_finite=sum(f['reading']['e_out_mm'] is not None for f in d['negatives']['no_sheet']),
            no_sheet_accepted_contours=sum(f['standalone_reason'] is None for f in d['negatives']['no_sheet'])),
        timing=timing,profile=c['per_stream'],regressions=dict(main_success=main['success'],main_n=main['tests_run'],
            learned_success=u['success'],learned_n=u['n'],specific_n=u['counts_by_module']['test_s2a2_outer']),
        constraints='Archive geometry used only for hash-identical native sensor reconstruction. Readings and decisions do not consume it. Proxy strips are not material row labels. No screened situation is an online or clinical result. No threshold tuning; no release even on positive screens.')
    io.put(io.OUT/'summary.json',decision)
    files=sorted(io.OUT.glob('*.json'))
    evidence={io.key(p):io.sha(p) for p in [*files,io.REG,io.COV,io.PROTO]}
    assert all(b'\r' not in (io.old.ROOT/n).read_bytes() for n in (evidence|reg['source_sha256']))
    io.parent()
    io.put(io.OUT/'delivery_sha256.json',dict(sha256=evidence,sources=reg['source_sha256'],input_files_reverified=len(reg['input_sha256']),
        parent_delivery_sha256=io.PARENT_HASH,baseline=reg['protocol']['baseline'],stop='S2-A2_OFFLINE_NO_RELEASE'))


if __name__=='__main__':
    {'regression':regression,'learn':learn,'seal':seal}[sys.argv[1]]()
