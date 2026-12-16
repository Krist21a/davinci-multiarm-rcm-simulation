"""Post hoc reference selection. No synthesized data are eligible for live use or scoring."""
from pathlib import Path
import math
import numpy as np

import phase4_reference_edge as edge
from phase4_reference_edge import (ROOT,HOME,DATA,read,sha,emit,check,STUDIES,SLOTS,
                                   WINDOW,diagnostic,sensor)

ID = 'phase4_reference_rounding_v1'
OUT = DATA/ID
BASE = HOME/edge.ID
PIN = '713276a8242c141571aed950172bfb9a1b27d8715267bdcf4a4052df8d3a0946'
WORKER = ROOT/'scripts/learn/phase4_reference_paths.py'
ORIGIN = np.array([384,224])
ORDER = ('old_old','new_new','old_new','new_old')


def plan():
    s = read(BASE/'summary.json')
    check(sha(BASE/'summary.json')==PIN and sha(BASE/'scores.json')==s['scores']
          and sha(BASE/'start.json')==s['start'] and read(BASE/'start.json')==edge.plan()
          and s['count']==8,'changed site')
    files = [Path(__file__),WORKER,BASE/'summary.json',BASE/'scores.json',BASE/'start.json',
             ROOT/'scripts/learn/s2u3b1_slit_reader_v5_1.py',ROOT/'scripts/learn/s2q2_optics_v1.py',
             ROOT/'scripts/learn/s2u3b_slit_net_v5.py']
    sources = read(BASE/'start.json')['sources']
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    return dict(id=ID,parent=PIN,sources=sources,order=list(ORDER),site=edge.SITE,
                design='Trace the integer choices made by the unmodified wide geometry on each of the '
                       'eight intact exposures. Both original series must reproduce their initial decisions '
                       'and all original rejected points. For sensitivity only, cross the recorded noisy RGB '
                       'and noisy depth channels within the same mount at the same calibrated optical pose. '
                       'Report all eight hybrid decisions separately, never as a success, eligibility or '
                       'a fallback. No raw clean data, motion, refits, retries or threshold changes.')


def pixels(module,slot):
    _,pair,images = diagnostic.load(module,slot)
    a,b,_ = images['wide']
    rgb = diagnostic.bind.response.mapped(a)
    check(sensor.optics.fingerprint((rgb,b))==pair['wide_hash'],'wrong input')
    return (rgb,b),sensor.validate_camera(pair)


def sites(row):
    offset = np.asarray(row['offset'])+ORIGIN
    output = []
    for p in row['path']:
        xy = np.array(p['xy'])
        check(xy.shape==(2,) and np.isfinite(xy).all() and np.array_equal(np.rint(xy),p['pixel'])
              and p['allowed']==(p['label'] in (0,2,3) and abs(p['measured']-p['expected'])<=.002),
              'changed raster test')
        output.append(dict(p,global_xy=(xy+offset).tolist(),sample=(np.array(p['pixel'])+offset).tolist()))
    return output


def measure():
    batch = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',batch)
    results = {}
    with sensor.channel(sensor.ADAPTER.v.optical.PY,WORKER) as ask:
        for slot in SLOTS:
            (old,a),(new,b) = [pixels(m,slot) for m in STUDIES]
            check(max(np.max(np.abs(x-y)) for x,y in zip(a,b,strict=True))<=1.e-8,'different camera pose')
            native = ask(WINDOW.FOCAL,[old,new])
            hybrids = ask(WINDOW.FOCAL,[(old[0],new[1]),(new[0],old[1])])
            results[slot] = dict(zip(ORDER,native+hybrids,strict=True))
    check(batch==plan(),'changed plan')
    emit(OUT/'observations.json',results)
    emit(OUT/'lock.json',dict(start=sha(OUT/'start.json'),observations=sha(OUT/'observations.json')))
    print('seal',sha(OUT/'lock.json'),flush=True)


def describe(row):
    points = sites(row)
    near = None
    if points:
        near = min(points,key=lambda p:math.dist(p['global_xy'],edge.SITE))
    return dict(reason=row['reason'],accepted=row['accepted'],count=len(points),
                selected=sum(p['sample']==edge.SITE for p in points),nearest=near,
                failed=[p['sample'] for p in points if not p['allowed']])


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==
          dict(start=sha(OUT/'start.json'),observations=sha(OUT/'observations.json'))
          and read(OUT/'start.json')==plan(),'unverified replay')
    actual = read(edge.BASE/'evidence.json')
    results = read(OUT/'observations.json')
    check(list(results)==SLOTS,'incomplete history')
    scores = {}
    for slot,rows in results.items():
        check(tuple(rows)==ORDER,'unpaired channels')
        scores[slot] = {k:describe(v) for k,v in rows.items()}
        for key,module in zip(ORDER[:2],STUDIES,strict=True):
            source = actual[module.ID][slot]
            obs = scores[slot][key]
            check(source['reason']==obs['reason'] and (source['action']=='UNCUT')==obs['accepted']
                  and obs['count']>0 and obs['failed']==[[p['x'],p['y']] for p in source['witness']['bad']],
                  'unmatched native reference')
    emit(OUT/'scores.json',scores)
    summary = dict(lock=pin,scores=sha(OUT/'scores.json'),matched=8,synthetic=8,
                   uncut={key:sum(row[key]['accepted'] for row in scores.values()) for key in ORDER},
                   qualification=False,authority=False,new_families=0)
    emit(OUT/'summary.json',summary)
    print(summary,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    from argparse import ArgumentParser
    parser = ArgumentParser()
    parser.add_argument('--score')
    args = parser.parse_args()
    if args.score:
        score(args.score)
    else:
        measure()
