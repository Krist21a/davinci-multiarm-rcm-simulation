"""Native return measurement along the normal of the initial optical chart, before material review."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_post_section as section
import phase4_bank_extension_audit as banks
import phase4_post_normal_rays as eye
from phase4_post_section import (ROOT,HOME,DATA,read,sha,emit,check,dual,study,run,material,POST,END,
                                 CONTROL,lock,PROBES,schedule,exp,flow,vision)

ID = 'phase4_post_normal_rays_v1'
OUT = DATA/ID
PIN = 'bd5ffb4dbcbccfdd828556f3c53bfdf75d30654403977ad8941911a798afffb2'
SECTION = '34ca2660fb1c11207cf40ae8060cb26aded23f08d18834d153e84724411966a3'


def plan():
    for m,d in ((section,SECTION),(banks,PIN)):
        p = m.OUT
        check(sha(p/'summary.json')==d==sha(HOME/m.ID/'summary.json')
              and read(p/'summary.json')['scores']==sha(p/'scores.json')==sha(HOME/m.ID/'scores.json')
              and read(p/'summary.json')['lock']==sha(p/'lock.json') and read(p/'lock.json')==lock(p)
              and read(p/'start.json')==m.plan(),'unbound source')
    files = [Path(__file__),*(Path(v.__file__) for v in (section,banks,eye,eye.jaw,vision,vision.local,
             eye.tracking,dual,material,exp,flow))]
    return dict(id=ID,parent=PIN,source=SECTION,slots=schedule(),levels=eye.LEVELS.tolist(),
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        authority=False,qualification=False,independent_trials=0,
        design='At every previously scored exposure, transport each original outer station by the '
        'measured local jaw flow and either zero longitudinal offset or the current observed inner '
        'station longitudinal displacement. Intersect the line along the optical normal with the '
        'native front in both directions, requiring a unique hit within 1 tracker pixel, 0.12 mm '
        'and a native plane fit on each exposure. No filled depth, choice by width, discarded rows '
        'or new images. Require both optical widths against loaded and last pre-cut references. '
        'Test the two sources independently then jointly. Compare with original three loaded spans. '
        'Conflict, missing support, or unsafe admissions bar deployment.')


def observe(g,n,tags,ask,cache):
    p = DATA/g
    f = read(p/'lock.json')
    d = read(dual.evidence(p/n,f,'run.json'))
    first = d['observations']['arrival']
    a = first['call']['result']
    check(first['steps']==144 and first['digest']==a['digest'] and a['bound'] and a['observed']
          and d[END]['consumed'],'unverified anchors')
    def image(k):
        return dual.image(p/n,f,k,(first if k=='arrival' else d[k])['digest'])
    anchors = [(image('arrival'),d['hold']['arrival']['reply']),
               (image(END),d['cycles']['2']['hold'][END]['reply']['current'])]
    values = {}
    for k,t in tags.items():
        ids = [first['digest'],d[END]['digest'],d[k]['digest']]
        now = image(k)
        key = (*ids,str((a,[v['facts'] for _,v in anchors],[v['measurement'] for _,v in anchors])))
        if key not in cache:
            _,single = exp.adjacent.PRIMARY(ask,None,now)
            cache[key] = eye.estimate(anchors,now,single['reply'],np.asarray(a['u']),np.asarray(a['v']))
        rec = cache[key]
        check(rec['images']==ids and d[k]['steps']==t,'changed optical exposure')
        values[k] = rec
    return values


def predict(cfg):
    hd = exp.hd
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    rows,cache = {},{}
    with (run.optics(),run.route.development(),
          patch.multiple(hd.io,RGB=(*hd.SHAPE,3),DEPTH=hd.SHAPE,send=hd.source.transmit),
          hd.hold.warm(hd.source.sensor.ADAPTER.v.optical.PY,hd.hold.WORKER) as ask):
        check(hd.hold.WORKER==flow.CALIBRATED,'changed worker')
        for g,group in cfg['slots'].items():
            rows[g] = {n:observe(g,n,tags,ask,cache) for n,tags in group.items()}
            print('measured',g,len(cache),flush=True)
    check(plan()==cfg,'changed sources')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(g,n,seq):
    p = DATA/g
    f = read(p/'lock.json')
    former = read(section.OUT/'scores.json')[g][n]
    with np.load(dual.evidence(p/n,f,'support.npz'),allow_pickle=False) as z:
        nodes = z['nodes']
    for k,x in seq.items():
        y = former[k]
        tick = schedule()[g][n][k]
        truth = material.spans(nodes[143],nodes[tick-1])
        check(truth==y['actual'] and tick==y['tick'] and x['rows']==y['rows'] and
              x['images']==[y['images'][0],*y['images'][2:]],'different history')
        x.update(actual=truth,tick=tick,geometry=y['geometry'])
    return seq


def summarize(rows):
    slots = schedule()
    check(list(rows)==list(slots),'missing cohort')
    tests = []
    for g,group in rows.items():
        check(list(group)==list(slots[g]),'missing cases')
        for n,h in group.items():
            check(list(h)==list(slots[g][n]),'lost observations')
            for k,x in h.items():
                check(not x['authority'] and len(set(x['images']))==3 and x['tick']==slots[g][n][k]
                      and list(x['references'])==['loaded','arrival'] and list(x['actual'])==list(material.STATIONS),
                      'different measurement')
                verdict = {}
                for key,s in x['references'].items():
                    check(list(s['tests'])==(list(eye.MODES) if s['motion'] else []),'missing modality')
                    for mode,q in s['tests'].items():
                        check(x['rows']==[r['row'] for r in q['stations']] and
                              q['summary']==eye.reduce_rows(q['stations']),'different result')
                        for r in q['stations']:
                            z = r['match']
                            if z['accepted']:
                                check(z['cycle_mm']<=.12 and z['cycle_px']<=1. and all(
                                    z[t]['unique'] and z[t]['spread_px']<=1. and z[t]['residual_mm']<=.12
                                    for t in ('forward','inverse')),'unverified correspondence')
                        verdict[key+'_'+mode] = q['summary']
                tests.append((g,x,verdict))
    groups = {}
    for name,cases in (('ordinary',(CONTROL,)),('nominal',section.deeper.GROUPS),('symmetric',(run.ID,)),
                       ('reserved',(study.ID,)),('challenge',PROBES),('all',slots)):
        batch = [(x,v) for g,x,v in tests if g in cases]
        results = {}
        for key in ('loaded','arrival','both'):
            for mode in (*eye.MODES,'both'):
                ids = [a+'_'+b for a in (('loaded','arrival') if key=='both' else [key])
                       for b in (eye.MODES if mode=='both' else [mode])]
                avail = [(x,v) for x,v in batch if all(i in v and v[i]['distinct'] for i in ids)]
                ok = [x for x,v in avail if all(v[i]['normal'] for i in ids)]
                results[key+'_'+mode] = dict(valid=len(avail),normal=len(ok),false=sum(
                    any(t['action']!='in_band' for t in x['actual'].values()) for x in ok))
        groups[name] = dict(n=len(batch),unique=len({tuple(x['images']) for x,v in batch}),
            geometries=len({x['geometry'] for x,v in batch}),results=results)
    return dict(groups=groups,authority=False,qualification=False,independent_trials=0)


def score(cfg,pin):
    check(pin==sha(OUT/'lock.json') and lock(OUT)==read(OUT/'lock.json') and read(OUT/'start.json')==cfg
          and not (OUT/'scores.json').exists(),'unverified observations')
    rows = {g:{n:grade(g,n,v) for n,v in group.items()}
            for g,group in read(OUT/'predictions.json').items()}
    report = summarize(rows)
    check(plan()==cfg and lock(OUT)==read(OUT/'lock.json'),'changed inputs')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    cfg = plan()
    if sys.argv[1:]==['--predict']:
        predict(cfg)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --score and prediction seal')
        score(cfg,sys.argv[2])
