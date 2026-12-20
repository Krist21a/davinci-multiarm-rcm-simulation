"""Forensic projection only, after sealing the visibility audit. Never an observation for motion."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import phase4_entrance_visibility_score as grader
from phase4_entrance_visibility_audit import (read,sha,emit,check,lock,ROOT,HOME,DATA,SLOTS,eye,
                                               replay,images,STAGES,CONTROL,NORMAL,RECOVERY)
run = grader.run
ID = 'phase4_entrance_occlusion_v1'
OUT = DATA/ID
PIN = '649a43d3b7946e0e339dabc1daa6b69de1e7e5df5ee0526310970e2d3f4a0c6b'


def plan(pin):
    p = HOME/run.ID
    r = read(p/'summary.json')
    check(pin==PIN==sha(p/'summary.json')==sha(run.OUT/'summary.json') and
          r['scores']==sha(p/'scores.json')==sha(run.OUT/'scores.json') and
          r['lock']==sha(p/'lock.json') and lock(run.OUT)==read(p/'lock.json') and
          r['scorer']==sha(Path(grader.__file__)) and read(p/'start.json')==run.plan(run.PIN),
          'different optical transfer')
    paths = [Path(__file__),*(Path(m.__file__) for m in (grader,run,run.moving,eye))]
    return dict(id=ID,inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
                optical_audit=pin,cases=read(p/'start.json')['cases'],stages=list(STAGES),
                authority=False,qualification=False,independent_trials=0,truth_only=True,
                design='After locking all optical observations, project the physical entrance endpoints '
                'through the calibrated WORK camera. Inspect all nine rays in a 3 by 3 neighborhood '
                'and the center separately. Reuse the instrument color predicate and compare observed '
                'depth to the projected point. Report both full metal and less conclusive partial overlap '
                'even when a wall measurement is missing. Do not label a neighboring patch as proof of '
                'tool identity or feed any of these physical pixels back to the optical reader.')


def patch_at(pixels,point):
    rgb,z,valid = pixels
    uv = eye.project(point)
    u,v = np.rint(uv).astype(int)
    check(1<=v<eye.SHAPE[0]-1 and 1<=u<eye.SHAPE[1]-1,'outside native work field')
    where = np.s_[v-1:v+2,u-1:u+2]
    color = rgb[where]
    r,g,b = color.astype(np.int16).transpose(2,0,1)
    metal = (b>r+5)&(g>r-5)&(b>g+4)&(g>42)&(g<245)
    wall = eye.wall(color)
    skin = eye.face(color)
    ok = valid[where]&np.isfinite(z[where])&metal
    closer = (point[2]-z[where][ok].astype(float))*1000.
    return dict(center=bool(metal[1,1]),metal=int(metal.sum()),wall=int(wall.sum()),skin=int(skin.sum()),
                depth_count=len(closer),nearest_mm=float(closer.max()) if len(closer) else None,
                farthest_mm=float(closer.min()) if len(closer) else None,
                median_mm=float(np.median(closer)) if len(closer) else None)


def collect(cfg):
    old = read(HOME/run.ID/'scores.json')
    result = {}
    with patch.dict(replay.old.host.packet.VIEWS,work=replay.old.window.VIEW):
        for g,selected in cfg['cases'].items():
            files = read(HOME/g/'lock.json')
            station = read(HOME/g/'registration.json')['station']
            R,t = (np.asarray(station[k]) for k in ('cam_R','cam_t'))
            records = result[g] = {}
            for n in selected:
                path = DATA/g/n
                check(all(sha(path/k)==files[n+'/'+k] for k in ('run.json','support.npz')),'different track')
                d = read(path/'run.json')
                with np.load(path/'support.npz',allow_pickle=False) as buf:
                    x = buf['nodes']
                samples = records[n] = {}
                for name,a in old[g][n]['observations']['rows'].items():
                    key = a['tag']
                    check(d[key]['steps']==a['step'] and d[key]['digest']==a['visual']['digest'],
                          'wrong assessed image')
                    pixels = images.frame(path,files,d,key)
                    points = (x[a['step']-1,0,11:13]-t)@R
                    samples[name] = {s:dict(patch_at(pixels,point),readable=s in a['visual']['sides'])
                                     for s,point in zip(eye.SIDES,points,strict=True)}
    return result


def summarize(rows,cfg):
    check(cfg['truth_only'] and not cfg['authority'] and list(rows)==list(cfg['cases']) and
          cfg['stages']==list(STAGES),'lost diagnostic boundary')
    stats = {name:dict(ends=0,readable=0,center=0,solid=0,solid_nearer=0,partial=0,clear_of_metal=0,
                       unreadable_clear=0,unreadable_with_wall=0,readable_solid=0) for name in STAGES}
    depths = []
    for g,records in rows.items():
        check(list(records)==cfg['cases'][g],'missing slot')
        for sample in records.values():
            check(list(sample)==list(STAGES),'missing exposure')
            for key,pair in sample.items():
                check(list(pair)==list(eye.SIDES),'missing endpoint')
                for m in pair.values():
                    seen,count = m['readable'],m['metal']
                    check(0<=m['depth_count']<=count and count+m['wall']+m['skin']<=9
                          and min(m['wall'],m['skin'])>=0 and (count!=9 or m['center'])
                          and (count or not m['center']),'invalid visibility patch')
                    if m['depth_count']:
                        check(m['farthest_mm']<=m['median_mm']<=m['nearest_mm'],'invalid depth')
                    else:
                        check(m['median_mm'] is m['farthest_mm'] is m['nearest_mm'] is None,'missing depth')
                    s = stats[key]
                    s['ends'] += 1
                    s['readable'] += int(seen)
                    s['center'] += int(m['center'])
                    s['solid'] += int(count==9)
                    s['solid_nearer'] += int(m['depth_count']==9 and m['farthest_mm']>0.)
                    s['partial'] += int(0<count<9)
                    s['clear_of_metal'] += int(count==0)
                    s['unreadable_clear'] += int(not seen and count==0)
                    s['unreadable_with_wall'] += int(not seen and count==0 and m['wall']>0)
                    s['readable_solid'] += int(seen and count==9)
                    if key=='arrival' and count==9 and m['depth_count']==9:
                        depths.append(m['median_mm'])
    return dict(stages=stats,arrival_median_range_mm=[min(depths),max(depths)] if depths else None,
                truth_only=True,authority=False,qualification=False,independent_trials=0)


def predict(pin):
    cfg = plan(pin)
    check(not OUT.exists(),'reused projection')
    raw = collect(cfg)
    check(cfg==plan(pin),'changed archive')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',raw)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def score(pin):
    cfg = read(OUT/'start.json')
    check(pin==sha(OUT/'lock.json') and lock(OUT)==read(OUT/'lock.json')
          and cfg==plan(cfg['optical_audit']) and not (OUT/'scores.json').exists(),'incorrect diagnostic seal')
    rows = read(OUT/'predictions.json')
    report = summarize(rows,cfg)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'supply audit seal')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
