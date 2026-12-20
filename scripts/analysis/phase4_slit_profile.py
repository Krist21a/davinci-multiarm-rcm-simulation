"""Freeze aperture profiles on native image pairs before assessing support and coverage."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import phase4_seam_visibility as visibility
from phase4_seam_visibility import prev,exp,ROOT,DATA,HOME,read,sha,emit,check,lock,narrow
import phase4_slit_profile_optics as optics

ID = 'phase4_slit_profile_v1'
OUT = DATA/ID
PIN = '103ea0eb20eefc725c30318082fa3a4afafda220e80b09eb817ad8bc35c2640e'
gap = prev.fields.old.GAP
fingerprint = prev.paired.host.optics.fingerprint


def plan():
    p = HOME/visibility.ID
    check(sha(p/'summary.json')==PIN==sha(visibility.OUT/'summary.json') and
          read(p/'summary.json')['scores']==sha(p/'scores.json')==sha(visibility.OUT/'scores.json')
          and read(p/'start.json')==visibility.plan(),'changed visibility study')
    inputs = [Path(__file__),*(Path(m.__file__) for m in
             (optics,optics.stock,optics.bank,optics.bank.curve,optics.bank.mouth,gap,gap.trial,gap.paired)),
             gap.RECORD/'start.json']
    return dict(id=ID,source=PIN,keys=read(HOME/prev.ID/'start.json')['keys'],centres=list(optics.ORIGINS),
        inputs={**read(p/'start.json')['inputs'],**{p.relative_to(ROOT).as_posix():sha(p) for p in inputs}},
        design='Retrospective alignment screen only. Use both unmodified rim anchors from wide optics. '
        'Transfer by calibrated focal lengths to the native narrow view. Sample 32 disjoint strips, '
        'bounded to four wide pixels each way along the normal. Require a unique near-to-far transition '
        'and at least twelve strips on each side. Report missing evidence, signed tilt, dispersion, '
        'position and strict absolute separation of partial versus full on every known endpoint. '
        'No threshold fitting. Earlier images are shape controls, never target labels. Suppressing all '
        'distant depth must invalidate every profile. Only after locking compare coverage of the pixels '
        'from the frozen fixed-vertex diagnostic. No command, target certificate or new trials.')


def detail(key):
    name,n,*rest = key.split('/')
    if name=='pilot':
        k = gap.trial.SCHEDULE[-1][-1]
        meta = read(gap.RECORD/'start.json')['frames'][n]
        check(meta[k]['stamp']==meta[gap.KEYS[-1]]['stamp'],'unpaired pilot')
        return narrow.crop(gap.paired.load(gap.RAW/n,k,meta[k]))
    tag, = rest
    root = DATA/name
    files = read(root/'lock.json')
    d = read(root/n/'run.json')
    frames = d[tag]['frames']
    check(frames['wide']['shutter']['stamp']==frames['narrow']['shutter']['stamp']==d[tag]['stamp'],
          'asynchronous narrow exposure')
    with patch.object(exp.sensor,'OUT',root),patch.dict(exp.sensor.packet.VIEWS,exp.camera.VIEWS):
        return exp.sensor.load(root/n,'park',3 if tag=='fourth' else 4,'narrow',frames,files)


def predict():
    cfg = plan()
    rows = {}
    for key,(_,wide) in prev.packets():
        image = detail(key)
        pins = [fingerprint(x) for x in (wide,image)]
        raw = optics.observe(wide,image)
        rgb,z,_ = image
        cut = np.where(z>.17,np.float32(0.),z)
        blank = optics.observe(wide,(rgb,cut,cut>0.))
        check(pins==[fingerprint(x) for x in (wide,image)] and key not in rows and
              (blank is None or all(q['summary'] is None for q in blank.values())),'changed or invented evidence')
        rows[key] = dict(pins=pins,profiles=raw,blank=blank)
    check(plan()==cfg and list(rows)==cfg['keys'],'missing shutters')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def coverage(profile,rays):
    xy = np.array([r[:2] for r in rays])
    u,d = optics.coordinates(profile['origin'],profile['angle'],xy).T
    used = (u>=-optics.HALF)&(u<optics.HALF)&(abs(d)<=optics.DEPTH)
    return [int(used.sum()),len(xy)]


def assess(rows,cfg):
    check(list(rows)==cfg['keys'] and list(optics.ORIGINS)==cfg['centres'],'incomplete scope')
    controls = read(HOME/prev.ID/'scores.json')
    existing = read(HOME/visibility.ID/'scores.json')
    values = {}
    for key,r in rows.items():
        check(r['pins'][0]==controls[key]['pins'][1] and r['group']==controls[key]['group'] and
              (r['profiles'] is None or list(r['profiles'])==cfg['centres']),'different control')
        for q in (r['blank'] or {}).values():
            check(q['summary'] is None and optics.summarize(q['columns']) is None,'false evidence')
        for k in cfg['centres']:
            v = (r['profiles'] or {}).get(k)
            if v:
                check(v['summary']==optics.summarize(v['columns']),'changed measured profile')
                if key in existing:
                    rays = existing[key]['views']['narrow']['rays']
                    check(r['coverage'][k]==coverage(v,rays),'different aperture coverage')
            values.setdefault(k,{}).setdefault(r['group'],[]).append(v and v['summary'])
    result = {}
    for k,b in values.items():
        check({g:len(v) for g,v in b.items()}==dict(full=11,partial=5,earlier=8),'wrong controls')
        groups = {}
        for g,items in b.items():
            useful = [v for v in items if v]
            def bounds(m):
                numbers = [abs(v[m]) for v in useful]
                return [min(numbers),max(numbers)] if numbers else None
            groups[g] = dict(n=len(items),measured=len(useful),tilt=bounds('tilt_px'),
                             spread=bounds('spread_px'),offset=bounds('offset_px'))
        a,c = groups['full'],groups['partial']
        ordered = {m:bool(a['measured']==a['n'] and c['measured']==c['n'] and a[m][1]<c[m][0])
                   for m in ('tilt','spread','offset')}
        result[k] = dict(groups=groups,ordered=ordered,coverage=np.sum([r['coverage'][k] for r in rows.values()
                         if k in r.get('coverage',{})],axis=0).tolist())
    return dict(results=result,shots=len(rows),authority=False,qualification=False,new_trials=0)


def score(pin):
    cfg = plan()
    check(read(OUT/'start.json')==cfg and sha(OUT/'lock.json')==pin and
          read(OUT/'lock.json')==lock(OUT) and not (OUT/'scores.json').exists(),'invalid optical lock')
    rows = read(OUT/'predictions.json')
    controls = read(HOME/prev.ID/'scores.json')
    existing = read(HOME/visibility.ID/'scores.json')
    for key,r in rows.items():
        check(r['pins'][1]==fingerprint(detail(key)),'changed narrow image')
        r['group'] = controls[key]['group']
        if key in existing:
            rays = existing[key]['views']['narrow']['rays']
            r['coverage'] = {k:coverage(v,rays) for k,v in (r['profiles'] or {}).items()}
    report = assess(rows,cfg)
    check(cfg==plan() and lock(OUT)==read(OUT/'lock.json'),'changed prediction')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(sys.argv[2])
