"""Post hoc surface-only ray audit of a refused intact reference. No optical decisions."""
from collections import Counter
from pathlib import Path
import math

import numpy as np

import phase4_resident_reference as diagnostic
from phase4_resident_reference import (ROOT,DATA,HOME,read,sha,emit,check,live,prior,
                                       SLOTS,STUDIES,WINDOW,sensor)
import phase4_wide_foreground as geometry

ID = 'phase4_reference_edge_v1'
OUT = DATA/ID
BASE = HOME/diagnostic.ID
PIN = '522600b571a724cd6403e017514658c3bbd0ec4719d75eabd9870eb0c1ca998b'
SITE = [637,473]


def plan():
    report = read(BASE/'summary.json')
    spec = read(BASE/'start.json')
    lock = read(BASE/'lock.json')
    check(sha(BASE/'summary.json')==PIN and sha(BASE/'lock.json')==report['lock']
          and lock==dict(start=sha(BASE/'start.json'),evidence=sha(BASE/'evidence.json'))
          and report['matched']==8 and spec==diagnostic.plan(),'unsealed diagnostic')
    rows = read(BASE/'evidence.json')
    bad = [(study,name,p['x'],p['y']) for study,group in rows.items() for name,item in group.items()
           for p in item['witness'].get('bad',[])]
    check(bad==[(live.ID,SLOTS[3],*SITE)],'different failure')
    files = [Path(__file__),Path(geometry.__file__),Path(geometry.surface.__file__),
             ROOT/'src/tissue/bilateral_contact_v1.lua',ROOT/'scripts/task/phase4_specimen.py',
             *(BASE/(k+'.json') for k in ('start','summary','lock','evidence'))]
    sources = dict(spec['sources'])
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    return dict(id=ID,site=SITE,diagnostic=PIN,sources=sources,
                design='Post hoc only. Use the sole failed intact ray and the same location in all '
                       'other intact references. Project the independent, intact mesh at step 144, '
                       'including contact flattening and lateral faces. Count centre and 8 half-pixel '
                       'intersections, compare the nearest measured narrow and wide returns without '
                       'interpolation or substitution. Report relative positions separately. A geometric '
                       'miss does not identify any background object. No feedback to vision or motion, '
                       'no new threshold, no permission, no qualification or new family.')


def narrow_location(x,y):
    w,h,angle = live.camera.VIEWS['narrow']
    focal = .5*w/math.tan(math.radians(angle)*.5)
    scale = focal/WINDOW.FOCAL
    uv = (np.array([x,y])-255.5)*scale+(np.array([w,h])-1)*.5
    i,j = map(int,np.rint(uv))
    check(0<=i<w and 0<=j<h,'ray outside narrow image')
    projected = (np.array([i,j])-(np.array([w,h])-1)*.5)/scale+255.5
    return (i,j),projected


def grade(module,name):
    slot = module.OUT/name
    lock = read(module.OUT/'lock.json')
    for key in ('result.json','support.npz','run.json'):
        check(sha(slot/key)==lock[name+'/'+key],'changed physical evidence')
    seed,pair,arrays = diagnostic.load(module,name)
    result = read(slot/'result.json')
    proof = read(BASE/'evidence.json')[module.ID][name]
    check(pair['wide_hash']==proof['digest'] and result['run_sha256']==sha(slot/'run.json')
          and sha(slot/'support.npz')==result['support_sha256'],'mismatched visit')
    step = 143
    sample = result['monitor'][step]
    R,t = sensor.validate_camera(pair)
    sheet = result['plain']['sheet']
    faces,counts = geometry.topology([])
    check(sample['time_s']==pair['stamp'] and result['plain']['skins']==counts==[1196,144]
          and read(slot/'run.json')['pair']['stamp']==pair['stamp'],'wrong intact state')
    with np.load(slot/'support.npz',allow_pickle=False) as data:
        vertices = geometry.vertices(data['nodes'][step],[sheet['u'],sheet['v']],
                                    result['effective_grip']['layer_m'],sample['contacts'],data['tcp'][step])
    camera = (vertices-t)@R
    x,y = SITE[0]-WINDOW.ORIGIN[1],SITE[1]-WINDOW.ORIGIN[0]
    narrow,ray = narrow_location(x,y)
    footprint = [[x+dx,y+dy] for dy in (-.5,0.,.5) for dx in (-.5,0.,.5)]
    hits = geometry.cast(camera,faces,footprint+[ray])
    def observed(kind,i,j,hit):
        rgb,z,valid = arrays[kind]
        mm = float(z[j,i])*1000 if valid[j,i] else None
        return dict(pixel=[i,j],rgb=rgb[j,i].tolist(),measured_mm=mm,kind=hit[0],sheet_mm=hit[1],
                    residual_mm=mm-hit[1] if hit[1] is not None and mm is not None else None)
    return dict(accepted=proof['accepted'],stage=proof['witness']['stage'],stamp=pair['stamp'],
                footprint=dict(Counter(k for k,d in hits[:9])),nearby_wide_xy=ray.tolist(),
                wide=observed('wide',x,y,hits[4]),narrow=observed('narrow',*narrow,hits[9]))


def summary(rows):
    check(list(rows)==[m.ID for m in STUDIES] and all(list(r)==SLOTS for r in rows.values()),'lost reference')
    all_rows = [r for group in rows.values() for r in group.values()]
    for row in all_rows:
        check(sum(row['footprint'].values())==9 and row['wide']['kind'] in row['footprint'],'missing footprint')
        for kind in ('wide','narrow'):
            o = row[kind]
            check((o['kind']=='miss')==(o['sheet_mm'] is None) and o['residual_mm']==(
                o['measured_mm']-o['sheet_mm'] if None not in (o['measured_mm'],o['sheet_mm']) else None),
                'inconsistent surface return')
    return dict(count=len(all_rows),misses=sum(r['wide']['kind']=='miss' for r in all_rows),
                mixed=sum('miss' in r['footprint'] and len(r['footprint'])>1 for r in all_rows),
                narrow_misses=sum(r['narrow']['kind']=='miss' for r in all_rows),
                authority=False,qualification=False,new_families=0)


if __name__=='__main__':
    protocol = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',protocol)
    rows = {m.ID:{name:grade(m,name) for name in SLOTS} for m in STUDIES}
    check(plan()==protocol,'different source')
    emit(OUT/'scores.json',rows)
    result = dict(summary(rows),start=sha(OUT/'start.json'),scores=sha(OUT/'scores.json'))
    emit(OUT/'summary.json',result)
    print(result,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)
