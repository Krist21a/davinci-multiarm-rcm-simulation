"""Training-only paired-input diagnostic for the Q2 all-refused outcome."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

import s2q2_run_v1 as q
from s2o1_local_pipe_v1_5 import channel


OUT=q.OUT.with_name('s2q2_reference_check_v1')
PROTO=q.PROTO.with_name(OUT.name+'.json')
REG=OUT/'registration.json'
RESULT=OUT/'decision.json'
MAN=OUT/'delivery_manifest.json'
WORKER=q.HERE/'s2q2_reference_optics_v1.py'
PIN='acd302d6065c8c81fc1c9fdb3bc0751196f3b06b6d9968af80bd8c8492a1d17e'
SRC=[Path(__file__).resolve(),WORKER,*q.SRC]


def start(plan):
    pm=q.WRITES['calibrate'][-1]
    paths=[pm,REG,PROTO,q.INDEX,q.WRITES['trainx'][1],*q.PARENTS,q.q.PROTO]
    if not plan:paths.extend([RESULT,MAN])
    caps=q.restrict(q.ROOT,q.EXT,paths,[REG,PROTO] if plan else [RESULT,MAN],[OUT] if plan else [])
    m=q.read(q.CHECK(pm,PIN));assert m['status']=='Q2_CALIBRATION_INCONCLUSIVE'
    for p in q.SRC:q.CHECK(p,m['files'][q.KEY(p)])
    train=q.read(q.CHECK(q.INDEX,m['files'][q.KEY(q.INDEX)]))['train']
    locked=q.read(q.CHECK(q.WRITES['trainx'][1],m['files'][q.KEY(q.WRITES['trainx'][1])]))['rows']
    assert len(locked)==len(train)==332 and all(v['reasons'][0]=='aperture:invisible_lips_or_apex' for v in locked)
    original={k:q.read(q.CHECK(p,h)) for k,p,h in [('q1',next(iter(q.PARENTS)),q.qb.Q1),('q1b',q.qb.MANIFEST,q.PARENTS[q.qb.MANIFEST])]}
    jobs=q.read(q.CHECK(q.q.PROTO,original['q1']['files'][q.KEY(q.q.PROTO)]))['jobs']
    assert all(jobs[r['ep']]['split']=='train' for r in train if r['set']=='q1')
    if not plan:
        spec=q.read(q.CHECK(PROTO,q.read(REG)['protocol']))
        assert spec['parent']==PIN and spec['sources']=={q.KEY(p):q.sha(p) for p in SRC}
    return caps,train,original


def register():
    start(True);assert not PROTO.exists() and not OUT.exists();OUT.mkdir()
    q.put(PROTO,dict(parent=PIN,sources={q.KEY(p):q.sha(p) for p in SRC},
        unit='Every one of the 332 sealed TRAIN target images, same designated previous and verified same-episode uncut optical REVIEW. No new simulation, cal, eval, native depth, scoring data, weight fit, threshold selection or online use.',
        intervention='Change only the reference tensor of the known failed Q2 descriptor forward. For CURRENT target compare self/previous/uncut; for PREVIOUS target compare current/uncut. All aperture, visibility, depth and tile constraints identical. Compare actual self refusal to the sealed v1 reason for every image.',
        report='Report single-image localized counts, complete matched training pairs, reasons. Two-frame bidirectional support requires both previous->current and current->previous; fixed-uncut temporal support requires uncut->current and uncut->previous. A recovered descriptor supports input-reference attribution for that same image only, never classification or generalization.',
        evaluation_access=False,calibration_access=False,no_M7=True,holdout_access=False))
    q.put(REG,dict(parent=PIN,protocol=q.sha(PROTO)))


def diagnose():
    caps,train,original=start(False);rows=[]
    with channel(q.optical.PY,WORKER) as ask:
        for r in train:
            m=original[r['set']];folder,rec=q.input_receipt(caps,m,r);idx=folder/'sensors.json'
            caps.add(idx);fs=q.read(q.CHECK(idx,rec['sensors']));u=fs[1]
            focal,imgs,hashes=q.pixels_for(caps,m,r)
            current=fs[2*(1+q.q.ROWS.index(r['row']))+1]
            assert np.array_equal(current['K'],u['K']) and all(np.allclose(current[k],u[k],atol=1e-7,rtol=0) for k in ('R','t'))
            caps.add(folder/u['file']);im,z=q.optical.d.algorithm.pixels(folder,u)
            result=ask(focal,[(im[224:736,384:896],z[224:736,384:896]),*imgs])
            assert result['self_current']=='aperture:invisible_lips_or_apex'
            result['bidirectional']=result['previous_current'] or result['current_previous']
            result['uncut_both']=result['uncut_current'] or result['uncut_previous']
            rows.append(dict(set=r['set'],ep=r['ep'],pair=r['pair'],packets=[u['sha256'],*hashes],reasons=result))
    summary={}
    for k in rows[0]['reasons']:
        usable=Counter(r['pair'] for r in rows if r['reasons'][k] is None)
        summary[k]=dict(localized=sum(usable.values()),complete_pairs=sum(v==2 for v in usable.values()),
            refusals=dict(Counter(r['reasons'][k] for r in rows if r['reasons'][k] is not None)))
    cleanup=q.q.p1.process_check();assert cleanup['ok']
    q.put(RESULT,dict(protocol=q.sha(PROTO),status='Q2_TRAIN_REFERENCE_DIAGNOSTIC',episodes=len(rows),summary=summary,
        rows=rows,calibration_access=False,evaluation_access=False,cleanup=cleanup,holdout_access=False,no_M7=True))
    q.put(MAN,dict(parent=PIN,files={q.KEY(p):q.sha(p) for p in (SRC[0],WORKER,PROTO,REG,RESULT)},holdout_access=False,no_M7=True))
    print(summary,q.sha(MAN),flush=True)


if __name__=='__main__':{'plan':register,'diagnose':diagnose}[sys.argv[1]]()
