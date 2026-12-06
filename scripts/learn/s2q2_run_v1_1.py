"""Write-once Q2 input-contract correction. Keep v1 weights recipe, labels and decision logic."""
from pathlib import Path
import sys

import numpy as np

import s2o1_local_pipe_v1_5 as triple
import s2q2_reference_v1 as diagnostic
import s2q2_run_v1 as v


NAME='s2q2_partial_heads_v1_1'
OUT=v.OUT.with_name(NAME)
PROTO=v.PROTO.with_name(NAME+'.json')
DIAG='b7616a0416b47c7f117b3c92db882500682c5eebba32f27801c74888864bf049'
WORKER=v.HERE/'s2q2_optics_v1_1.py'
WRITES={k:tuple(PROTO if p==v.PROTO else OUT/p.name for p in ps) for k,ps in v.WRITES.items()}
_,REG,INDEX=WRITES['plan']
SRC=[Path(__file__).resolve(),WORKER,Path(diagnostic.__file__),diagnostic.WORKER,*v.SRC]
SHARED=dict(OUT=OUT,REG=REG,PROTO=PROTO,INDEX=INDEX,WRITES=WRITES,SRC=SRC)
bind=v.q.p1.bind
common=bind(v.common,**SHARED)
features=bind(v.features,**SHARED)
fit=bind(v.fit,**SHARED,common=common,features=features)
predict=bind(v.predict,**SHARED,common=common,features=features)
calibrate=bind(v.calibrate,**SHARED,common=common)


def plan():
    old_manifest=v.WRITES['calibrate'][-1]
    v.restrict(v.ROOT,v.EXT,[old_manifest,v.PROTO,v.INDEX,diagnostic.MAN,v.optical.ASSET,INDEX,PROTO,REG],
        WRITES['plan'],[OUT])
    old=v.read(v.CHECK(old_manifest,diagnostic.PIN));v.CHECK(diagnostic.MAN,DIAG)
    assert old['status']=='Q2_CALIBRATION_INCONCLUSIVE'
    spec=v.read(v.CHECK(v.PROTO,old['files'][v.KEY(v.PROTO)]));idx=v.read(v.CHECK(v.INDEX,spec['split_index']))
    v.CHECK(v.optical.ASSET,v.optical.NET_PIN)
    assert not OUT.exists() and not PROTO.exists() and v.q.p1.process_check()['ok']
    OUT.mkdir();v.put(INDEX,idx);assert v.sha(INDEX)==spec['split_index']
    v.put(PROTO,dict(spec,stage='Q2.1 corrected optical context, development fit/calibration only',
        sources={v.KEY(p):v.sha(p) for p in SRC},failed_parent=diagnostic.PIN,training_only_reference_check=DIAG,
        context_change='ONLY functional change from v1: provide sensor-only uncut REVIEW ref (serial 1, same episode and camera) as the frozen slit reference for each encoder call. The variant code names single and temporal denote one or two POSTCUT frames, NOT one or two total inputs. Uncut reference is mandatory; never substitute a self-reference. Missing or nonconforming registered packet is a data integrity refusal, never a certificate. For deployment the existing READ reference must also be committed by the frozen reader; this run does not replay or authorize it.',
        input='Same sealed 166 training pairs and all 128 calibration episodes, same rows/strata. Worker sees measured RGB/noisy depth and focal for (uncut, previous, current) only. No weights, logits, thresholds or label-dependent choice inherited from v1. Uncut+current variant does not use the previous image. Uncut+previous+current variant localizes both against the same uncut token.',
        optics='Identical frozen slit, numerical policy, ROI, aperture/foreground, tool and missing-evidence rules as v1. Only the feature forward reference changes, from self to the uncut REVIEW. Both variants veto only. No READ thresholds, noise masking or weights relaxed.',
        reuse='Q2 v1 previously opened the calibration labels after freezing empty predictions. They remain calibration, never fresh validation. The diagnostic establishing the input repair used training images ONLY; extraction/fitting/variant selection rules otherwise byte-identical to v1. Require v1.1 heads and raw calibration predictions locked before label use. Q3 remains untouched.'))
    v.put(REG,dict(protocol=v.sha(PROTO),index=v.sha(INDEX),parents=list(v.PARENTS.values()),correction_parent=diagnostic.PIN,reference_check=DIAG))


def pixels_for(caps,m,r):
    focal,imgs,hashes=v.pixels_for(caps,m,r);folder,rec=v.input_receipt(caps,m,r)
    fs=v.read(v.CHECK(folder/'sensors.json',rec['sensors']));u=fs[1];b=fs[2*(1+v.q.ROWS.index(r['row']))+1]
    assert (u['role'],u['serial'])==('review_ref',1) and np.array_equal(b['K'],u['K'])
    assert all(np.allclose(b[k],u[k],rtol=0,atol=1e-7) for k in ('R','t'))
    caps.add(folder/u['file']);im,z=v.optical.d.algorithm.pixels(folder,u)
    # Preserve the pinned scorer's previous/current hash positions 0/1.
    return focal,[(im[224:736,384:896],z[224:736,384:896]),*imgs],[*hashes,u['sha256']]


extract=bind(v.extract,**SHARED,common=common,pipe=triple,WORKER=WORKER,pixels_for=pixels_for)


if __name__=='__main__':
    mode=sys.argv[1]
    if mode in ('trainx','calx'):extract(mode)
    else:{'plan':plan,'fit':fit,'predict':predict,'calibrate':calibrate}[mode]()
