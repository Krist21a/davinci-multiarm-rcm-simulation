"""Scorer-only, fixed support ablation of the depth-noise contribution to center offset."""
from pathlib import Path
import sys
import traceback

import numpy as np

import s2q3_entry_quality_v1 as qual


v=qual.v
NAME='s2q3_entry_support_v1'
OUT=qual.OUT.with_name(NAME)
PROTO=qual.PROTO.with_name(NAME+'.json')
REG,START,DEC,MAN=[OUT/p.name for p in (qual.REG,qual.START,qual.DEC,qual.MAN)]
PIN='b45ac23f07888cecec8e77f3460d9d9581d58de40c50a7e9daf3ecb2fdee6ae2'
W=v.HERE/'s2q3_entry_support_worker_v1.py'
SRC=[Path(__file__).resolve(),W,*qual.SRC]


def refit(u,keep,z):
    A=np.column_stack((u,np.ones(len(u))))
    beta,_,rank,s=np.linalg.lstsq(A[keep],1/z[keep],rcond=None)
    assert rank==3 and s[-1]>=1e-4*s[0] and np.all(A@beta>0)
    fit=1/beta[-1];med=np.median(z)
    # The center-to-support gradient is estimated from the same plane, not from
    # direct observations of a material point at the station center.
    supported=1/np.median((A@beta)[keep])
    return dict(fit_mm=float(1000*fit),median_mm=float(1000*med),offset_mm=float(1000*(fit-med)),
        center_minus_typical_fitted_support_mm=float(1000*(fit-supported)))


def run(mode):
    writes=[PROTO,REG] if mode=='plan' else [START,DEC,MAN]
    qm_path=qual.parent.d.old.QM
    caps=v.restrict(v.ROOT,v.EXT,[qual.MAN,qual.DEC,qm_path,v.q.PROTO,PROTO,REG,*writes],writes,[OUT] if mode=='plan' else [])
    m=v.read(v.CHECK(qual.MAN,PIN));d=v.read(v.CHECK(qual.DEC,m['files'][v.KEY(qual.DEC)]))
    assert d['status']=='PLANE_QUALITY_ATTRIBUTED' and len(d['rows'])==22
    qm=v.read(v.CHECK(qm_path,v.qb.Q1));jobs=v.read(v.CHECK(v.q.PROTO,qm['files'][v.KEY(v.q.PROTO)]))['jobs']
    spec=dict(parent=PIN,episodes=[row['ep'] for row in d['rows']],source={v.KEY(x):v.sha(x) for x in SRC},
        design='Post-hoc explanation only, 11 sealed pairs in order, same failing bank and homologous control. Frozen optical worker receives original RGB/noisy depth only and returns its exact pixel coordinates, offsets, retained inliers, original measurements and fitted value. Scorer checks each original sample against archived noisy pixels and reproduces center within 1e-8 mm. In the same design matrix and with exactly the same final inlier mask, replace only measured depths by archived pre-noise native depths; recompute 1/z least-squares and median of all original valid support pixels. No refits of the mask, no missing pixel filled. Record center-minus-median and local plane contribution (center prediction minus median plane depth on retained support). Negative native offset indicates a directional local depth trend on selected support prior to injected noise, NOT truth at subpixel center or qualification. Count original 3 mm exceedances that persist without noise on fixed support. Do not rerun decision/threshold on native, change readout, or include scorer outputs in perception. No historical evaluation accessed.')
    if mode=='plan':
        assert not OUT.exists() and not PROTO.exists();OUT.mkdir();v.put(PROTO,spec);v.put(REG,dict(protocol=v.sha(PROTO)));return
    assert mode=='run' and v.read(v.CHECK(PROTO,v.read(REG)['protocol']))==spec
    v.put(START,dict(protocol=v.sha(PROTO)));rows=[];err=None
    try:
        with qual.parent.d.channel(v.optical.PY,W) as ask:
            for a,b in zip(d['rows'][::2],d['rows'][1::2],strict=True):
                bank,=[n for n,x in enumerate(a['result']['banks']) if x['failed']['center_offset']]
                for rec in (a,b):
                    i=rec['ep'];assert jobs[i]['split'] in ('train','calibration')
                    root,receipt=v.input_receipt(caps,qm,dict(set='q1',ep=i));idx=root/'sensors.json';caps.add(idx)
                    f=v.read(v.CHECK(idx,receipt['sensors']))[1];assert f['role']=='review_ref' and f['file']=='sensor_001.npz' and f['sha256']==rec['sha']
                    path=root/f['file'];caps.add(path)
                    with np.load(v.CHECK(path,f['sha256']),allow_pickle=False) as z:
                        img,meas,native=z['rgb'],z['depth'],z['native_depth']
                    sl=np.s_[224:736,384:896];pkt=(img[sl],meas[sl]);w=ask(f['K'][2],[pkt,pkt])
                    witness=w['banks'][bank];old=rec['result']['banks'][bank]
                    assert w['uncut']==rec['control']==witness['passed']
                    xy=np.asarray(witness['xy']);x,y=xy.T;u=np.array(witness['u']);keep=np.array(witness['kept'])
                    observed=meas[y,x].astype(float);raw=native[y,x].astype(float)
                    assert np.array_equal(observed,witness['depth']) and len(raw)==old['n'] and keep.sum()==old['kept'] and np.all(raw>0)
                    s=refit(u,keep,observed);n=refit(u,keep,raw)
                    assert abs(s['fit_mm']-old['fitted_mm'])<1e-8 and abs(s['offset_mm']-old['center_minus_median_mm'])<1e-8
                    rows.append(dict(ep=i,control=rec['control'],bank=bank,sha=f['sha256'],observed=s,native_fixed_support=n,
                        native_still_exceeds=bool(abs(n['offset_mm'])>3),noise_delta_mm=s['offset_mm']-n['offset_mm']))
    except Exception:err=traceback.format_exc()
    ok=not err and len(rows)==22
    status='SUPPORT_ABLATION_COMPLETE' if ok else 'SUPPORT_ABLATION_HARD_STOP'
    v.put(DEC,dict(status=status,protocol=v.sha(PROTO),start=v.sha(START),rows=rows,error=err,worker_exited=ok,online_actions=0))
    v.put(MAN,dict(status=status,parent=PIN,files={v.KEY(p):v.sha(p) for p in [*SRC,PROTO,REG,START,DEC]}))
    print(status,err,v.sha(MAN))


if __name__=='__main__':run(sys.argv[1])
