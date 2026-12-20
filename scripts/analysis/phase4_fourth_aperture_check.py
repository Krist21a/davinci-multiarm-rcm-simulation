"""Count direct instrument-mask intersections on the existing optical slit transects."""
from pathlib import Path
import sys
import json

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
from phase4_fourth_return_transfer import run,image,read,evidence,sha,SLOTS,DATA,RAW,check,PARK,NEXT
import phase4_terminal_aperture_optics as eye

GROUPS = ('phase4_visual_resume_v16',run.ID)


def inspect(frame,axes):
    origin,u,v = np.array([axes[k] for k in ('front_m','u','v')])
    pitch = axes['length_mm']/13.
    half = axes['half_mm']
    obs = eye.observe(frame,origin,u,v,half,axes['length_mm'])
    bands = {}
    for key,ts in zip(eye.BANDS[:2],eye.levels(pitch)[:2],strict=True):
        hits = []
        for t in ts:
            xyz = origin+.001*(eye.aperture.OFFSETS[:,None]*u+t*v)
            section = eye.aperture.skin(xyz,frame[0],eye.K,np.cross(u,v),half)
            check(section is not None,'unobservable optical projection')
            x,y = np.rint(section[0]).astype(int).T
            mask = eye.aperture.direct.metal(frame[0][y,x][None])[0]
            offsets = eye.aperture.OFFSETS[mask]
            hits.append(None if not len(offsets) else float(np.min(abs(offsets))))
        bands[key] = dict(readable=obs['bands'][key]['summary']['n'],
                          masked=sum(x is not None for x in hits),nearest_mm=hits)
    return bands


def read_pairs():
    records = {}
    for g in GROUPS:
        p = DATA/g
        f = read(p/'lock.json')
        check(sha(p/'lock.json')==(RAW if g==run.ID else sha(run.HOME/g/'lock.json')),'changed run')
        for n in SLOTS:
            d = read(evidence(p/n,f,'run.json'))
            if NEXT not in d:
                check(g==run.ID and PARK not in d,'unexpectedly missing frame')
                continue
            a = d['observations']['arrival']['call']['result']
            check(a['digest']==d['observations']['arrival']['digest'] and a['observed'] and a['bound']
                  and d[NEXT]['steps']-d[PARK]['steps']==15 and d[NEXT]['digest']!=d[PARK]['digest'],
                  'unverified optical reference or interval')
            records[g+'/'+n] = {k:inspect(image(p/n,f,k,d[k]['digest']),a) for k in (PARK,NEXT)}
    return records


def summarize(records):
    expected = [g+'/'+n for g in GROUPS for n in SLOTS if g!=run.ID or n in SLOTS[2:]]
    check(list(records)==expected,'incomplete paired comparison')
    result = {}
    for k in (PARK,NEXT):
        samples = [v[k][band] for v in records.values() for band in ('near','middle')]
        for x in samples:
            check(len(x['nearest_mm'])==7 and x['masked']==sum(v is not None for v in x['nearest_mm'])
                  and 0<=x['readable']<=7-x['masked'],'invalid transect accounting')
        result[k] = dict(transects=7*len(samples),readable=sum(x['readable'] for x in samples),
                         masked=sum(x['masked'] for x in samples),
                         center=sum(y==0. for x in samples for y in x['nearest_mm']))
    return result


if __name__=='__main__':
    print(json.dumps(summarize(read_pairs())))
