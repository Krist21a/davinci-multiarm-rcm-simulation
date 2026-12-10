"""Versioned offline regressions and conservative S2-A3 closeout."""
from collections import Counter
import runpy
import subprocess
import sys
import unittest

import s2a3_inventory as io


def regression():
    io.start('regression')
    if io.REG.exists() or io.COV.exists():
        raise FileExistsError('regression paths already used')
    f=io.ROOT/'scripts/tests/run_regressions.py'
    sys.argv=[str(f),'--out',str(io.REG)];sys.path[0]=str(f.parent)
    runpy.run_path(str(f),run_name='__main__')


def learn():
    io.start('learn')
    p=io.OUT/'learning_tests.json'
    if p.exists():
        raise FileExistsError(p)
    def ids(t):
        return [i for c in t for i in ids(c)] if isinstance(t,unittest.TestSuite) else [t.id()]
    suite=unittest.defaultTestLoader.discover(str(io.HERE),pattern='test_*.py');names=ids(suite)
    res=unittest.TextTestRunner(verbosity=2).run(suite)
    ok=res.wasSuccessful() and not res.skipped and res.testsRun==len(names)
    io.put(p,dict(success=ok,tests_run=res.testsRun,failures=len(res.failures),errors=len(res.errors),skips=len(res.skipped),
        counts=Counter(s.split('.')[0] for s in names),ids=names,failed_details=[str(t)+': '+s for t,s in [*res.errors,*res.failures]]))
    if not ok:
        raise RuntimeError('learning suite failed')


def seal():
    reg=io.start('seal')
    m=io.read(io.OUT/'m6_screen.json');d=io.read(io.OUT/'train_screen.json')
    lat=io.read(io.OUT/'latency.json');tests=io.read(io.OUT/'learning_tests.json');main=io.read(io.REG)
    neg=d['negatives']
    assert len(neg['records'])==62 and len(d['records'])==166
    for case,count in (('nominal',4),('relax_large',7)):
        assert len(m['cases'][case])==1+count and all(not any(f['palette']['after'].values()) for f in m['cases'][case])
    for v in ('main','hd'):
        cam=lat['cameras'][v]
        pool=[f for f in [*d['records'],*d['supplemental_timing_only']] if f['view']==v and f['reading']['usable']]
        if cam['status']=='MEASURED_REAL_OUTER_PATH':
            assert cam['eligible']==len(pool)
            for mode in ('serial','pipeline'):
                rows=io.read(io.OUT/f'latency_{v}_{mode}.json')['rows']
                assert len(rows)==200 and all(r['outer']['usable'] and r['outer']['e_out_mm'] is not None for r in rows)
        else:
            assert cam['n']==0 and not pool
    status=dict(m6_pass=m['passed'],nominal_D_train_pass=d['nominal_passed'],negative_controls_pass=neg['passed'],
                main_regression_pass=main['success'],learning_pass=tests['success'])
    ref=m['cases']['relax_large'][0]['contour']
    summary=dict(status='HARD_STOP_S2_A3_OFFLINE',gates=status,proxy_screen_pass=all(status.values()),
        release_S2B=False,mechanical_envelope_mm=9.,deadband_mm=.12,max_MAD_mm=.15,
        m6=dict(optical_reference=ref,unrecovered_detected=m['detected'],unrecovered_total=m['opportunities'],
                recovery_monotone_to_band=m['monotone_to_band'],nominal=m['nominal'],
                rows={c:[dict(tick=f['tick'],reason=f['contour']['reason'],reading=f['reading'],score=f['score']) for f in fs[1:]] for c,fs in m['cases'].items()},
                capture_scope=m['scope']),D_train=d['summary'],
        controls=dict(real_views=len(neg['records']),standalone_false_accepts=sum(f['standalone'] is None for f in neg['records']),
                      finite_no_sheet=sum(f['reading']['e_out_mm'] is not None for f in neg['records']),synthetic=neg['synthetic']),
        eligible_supplemental={v:dict(frames=sum(f['view']==v for f in d['supplemental_timing_only']),
            usable=sum(f['view']==v and f['reading']['usable'] for f in d['supplemental_timing_only'])) for v in ('main','hd')},
        latency=lat,regressions=dict(main=main['tests_run'],learning=tests['tests_run'],specific=tests['counts']['test_s2a3_outer_3d']),
        limits='One M6 trajectory per condition, not population efficacy. Reference dimensions are observed 3D extents, not complete ground truth. No S2-B, controller change or clinical claim.')
    for n,h in reg['input_sha256'].items():
        io.checked(io.ROOT/n,h)
    io.parents()
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=io.ROOT).decode().strip()==reg['protocol']['baseline']
    io.put(io.OUT/'summary.json',summary)
    files=[*sorted(io.OUT.glob('*.json')),io.REG,io.COV,io.PROTO]
    hashes={io.key(p):io.sha(p) for p in files}|reg['source_sha256']
    assert all(b'\r' not in (io.ROOT/n).read_bytes() for n in hashes)
    io.put(io.OUT/'delivery_sha256.json',dict(sha256=hashes,inputs_reverified=len(reg['input_sha256']),
        baseline=reg['protocol']['baseline'],parent_delivery=[reg['protocol']['S2_A_delivery'],io.PARENT],stop='S2-A3 offline only'))


if __name__=='__main__':
    {'regression':regression,'learn':learn,'seal':seal}[sys.argv[1]]()
