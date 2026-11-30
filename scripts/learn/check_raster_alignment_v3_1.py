"""Training-only falsification: 25 principal-point shifts versus source-specified slope offset."""
import itertools

import numpy as np

from raster_v3_1 import CPP, DLL, FACTOR, RUN, STORE, UPSTREAM, UPSTREAM_SHA, Jaws, build
from s1c_features_v1 import jaws_depth
from s1c_oracle_probe_v3 import replay, scorer_visibility
import stage1_errata_v1_2 as err
from stage1_errata_v1_2 import data, io

GRID = list(itertools.product((-1.,-.5,0.,.5,1.),repeat=2))
NAME = 'source_offset_factor_0p5'


def pose(a,pfx):
    Y = a['label_yaw_M']
    return a[pfx+'cam_R'].T@Y[:3,:3],(Y[:3,3]-a[pfx+'cam_t'])@a[pfx+'cam_R'],float(a['label_jaw_rad'])


def stats(x):
    return dict(n=len(x),min=float(min(x)) if len(x) else None,p50=float(np.median(x)) if len(x) else None,
                p90=float(np.quantile(x,.9)) if len(x) else None,max=float(max(x)) if len(x) else None)


def main():
    err.bind('D_train')
    eps = replay()
    cad = io.cutter(eps[0]['folder'].parents[2])
    mesh = Jaws(cad)
    RUN.mkdir(exist_ok=False)
    STORE.mkdir(exist_ok=False)
    native = build()
    reg = RUN/'alignment_registration.json'
    io.write(reg,dict(amendment_sha256=err.SIGNED,native=native,cad_sha256=io.CAD_SHA,indices=[e['index'] for e in eps],
            source_sha256=io.sources('raster_v3_1.py','raster_v3_1.cpp','check_raster_alignment_v3_1.py',
                   's1c_features_v1.py','markerless_stage1_data.py','s1c_oracle_probe_v3.py'),
            reference={'url':UPSTREAM,'sha256':UPSTREAM_SHA,'lines':'259-261,519-521','glPolygonOffset':[.5,0.]},
            methods='All zero-noise coarse_clear frames. Ep4 discovery, all remaining seed groups for replication. '
            'du,dv added to projected uv (not shifted observations). 25 shift-only candidates; compare source '
            'fixed polygon factor 0.5 at zero shift, no tuned coefficient. Score common pixels with old raw '
            'jaw optical mask (within 0.5mm of old CAD), decoded-valid and all candidates rendered; also '
            'report fixed baseline support without candidate intersection. No refitting masks per candidate. '
            'Choose ep4 best shift by median per-frame median absolute pixel residual. Source explanation must '
            'pass |signed frame median p50|<0.03mm and median absolute pixel residual <0.03mm in each '
            'view and each subgroup. No raw data in estimator.'))
    methods = [str(off) for off in GRID]+[NAME]
    measurements = {v:[] for v in data.VIEWS}
    for ep in eps:
        for r in ep['frames']:
            if r['sigma_m']!=0:
                continue
            with np.load(data.checked(ep['folder']/r['name'],r['sha256']),allow_pickle=False) as a:
                for view,pfx in zip(data.VIEWS,('','hd_')):
                    _,vis = scorer_visibility(a,pfx)
                    if vis!='coarse_clear':
                        continue
                    _,z,k = io.decoded(a,r,view)
                    crop,_ = data.native_crop(a[pfx+'intrinsics'])
                    raw = a[pfx+'depth'][crop].astype(float)
                    args = (*pose(a,pfx),k)
                    baseline = jaws_depth(cad,*args)
                    idx = np.where(np.isfinite(baseline)&(z>0)&(abs(baseline-raw)<=.0005))
                    full = {}
                    for off in GRID:
                        zz = mesh.render(*args,offset=off,factor=0.)
                        if off==(0.,0.) and not np.allclose(baseline[idx],zz[idx],atol=1e-9,rtol=0):
                            raise ValueError('native depth does not reproduce archived jaws at zero offset')
                        full[str(off)] = zz[idx]
                    full[NAME] = mesh.render(*args)[idx]
                    common = np.isfinite(np.stack(list(full.values()))).all(0)
                    measures = {}
                    for name,values in full.items():
                        all_r = 1000*(raw[idx]-values)
                        retain = all_r[np.isfinite(all_r)]
                        rv = all_r[common]
                        measures[name] = dict(bias=float(np.median(rv)) if len(rv) else None,
                            mae50=float(np.median(abs(rv))) if len(rv) else None,
                            fixed_support_bias=float(np.median(retain)) if len(retain) else None)
                    measurements[view].append(dict(index=ep['index'],frame=r['name'],common=int(common.sum()),
                                                   baseline_support=len(common),measures=measures))
    summary = {}
    for view,rs in measurements.items():
        summary[view] = {}
        for subset,rows in (('ep4',[r for r in rs if r['index']==4]),('replication',[r for r in rs if r['index']!=4]),('all',rs)):
            agg = {m:{k:stats([r['measures'][m][k] for r in rows if r['measures'][m][k] is not None])
                      for k in ('bias','mae50','fixed_support_bias')} for m in methods}
            best = min(methods[:-1],key=lambda m:agg[m]['mae50']['p50'])
            summary[view][subset] = dict(frames=len(rows),common_pixels=sum(r['common'] for r in rows),
                                         best_shift=best,stats_mm=agg)
    passed = all(s['stats_mm'][NAME]['bias']['n']==s['frames']>0 and
                 abs(s['stats_mm'][NAME]['bias']['p50'])<.03 and s['stats_mm'][NAME]['mae50']['p50']<.03
                 for groups in summary.values() for s in groups.values())
    io.write(RUN/'raster_alignment_check.json',dict(registration_sha256=data.sha(reg),passed=passed,
        archive_raw_reference='jaw_only; measured depth at zero sigma, original decoder validity. '
        'native_crop c=(W/2-x-.5,H/2-y-.5), integer samples after top-bottom flip. '
        'OpenGL window depth A-B/z: polygon offset +0.5 max abs window gradients corresponds to '
        'q=1/z minus 0.5 max(abs(dq/du),abs(dq/dv)) before z-testing. No principal point shift.',
        summary=summary,frames=measurements))
    for v,g in summary.items():
        a = g['all']
        print(v,a['frames'],'best shift',a['best_shift'],'median absolute error',
              a['stats_mm'][a['best_shift']]['mae50']['p50'],'source',a['stats_mm'][NAME],flush=True)
    if not passed:
        raise RuntimeError('source geometry did not qualify; no candidate release')


if __name__=='__main__':
    main()
