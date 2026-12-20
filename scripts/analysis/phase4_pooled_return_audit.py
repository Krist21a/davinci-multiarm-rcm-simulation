"""Preregistered retrospective measurement of pooled native support with independent optical vetoes."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_post_section as section
import phase4_bank_extension_audit as banks
import phase4_post_normal_audit as prior
import phase4_pooled_return as eye
import phase4_surface_witness as wide
import phase4_normal_resume as local
from phase4_post_section import (ROOT,HOME,DATA,read,sha,emit,check,dual,study,run,material,POST,END,
                                 CONTROL,lock,PROBES,schedule,exp,flow,vision)

ID = 'phase4_pooled_return_v1'
OUT = DATA/ID
PIN = '5ed969e4eb185a847dc1c3ab8c616c8fd8ecc801792f391f70449b925508db78'


def plan():
    p = prior.OUT
    check(sha(p/'summary.json')==PIN==sha(HOME/prior.ID/'summary.json')
          and read(p/'summary.json')['scores']==sha(p/'scores.json')==sha(HOME/prior.ID/'scores.json')
          and read(p/'summary.json')['lock']==sha(p/'lock.json') and read(p/'lock.json')==lock(p)
          and read(p/'start.json')==prior.plan(),'unbound source')
    locks = {}
    for g in (run.ID,study.ID):
        q = DATA/g/'dual'
        check(lock(q)==read(q/'lock.json') and sha(q/'lock.json')==sha(HOME/g/'dual/lock.json') and
              read(q/'start.json')['physical']==sha(DATA/g/'lock.json'),'different wide controls')
        locks[g] = sha(q/'lock.json')
    paths = [Path(__file__),*(Path(m.__file__) for m in (prior,banks,eye,eye.eye,eye.agreement,
             eye.support,eye.support.primary,eye.support.source.sensor.visibility,eye.peak,eye.bank,
             wide,wide.signed,local,dual,material,exp,flow))]
    return dict(id=ID,parent=PIN,slots=schedule(),wide=locks,
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
        authority=False,qualification=False,independent_trials=0,
        design='Pool the longitudinal displacements of all original rows by their median. Require '
        'fresh native bidirectional normal intersections on every row, unique cells, agreement with '
        'all available corresponding row-wise matches on at least n-1 rows, visible contour agreement '
        'and in-band 3D spans from load and arrival. Retain any complete row-wise veto. For paired '
        'images require both lip-derived local spans on raw and monotone channels, raw full span, '
        'and a stationary peak bracket since the last return or fixture start. Measure all challenges '
        'even when the original reading was not missing. Require a confirmed park width and original '
        'isolated missing reading for a return candidate. No inference from missing wide controls. '
        'Both reserved returns must pass, no unsafe joint positives even before the eligibility gate.')


def bilateral(g,n,k,d,image,axis):
    if g not in banks.PINS or k not in list(banks.schedule()[g][n])[1:]:
        return None
    b = read(banks.OUT/'predictions.json')[g][n][k]['observation']
    check(b['ids'][2:]==[d[j]['digest'] for j in (k,banks.WIDE[k])],'wrong paired views')
    u = np.asarray(axis['u'])
    if g in PROBES:
        motion = eye.peak.screen(b['wide'],u)
        ref = b['ids'][1]
        confirmed = missing = False
    else:
        last = d['dual_evidence'][d['recovery']['observed'][-1]]['wide']
        ref = d[last]['digest']
        motion = eye.peak.observe(image(last),image(banks.WIDE[k]),u)
        check(motion['images']==[ref,b['ids'][3]],'different stop')
        view = read(DATA/g/'dual/predictions.json')[n][k]['view']
        check(view['images']==[axis['digest'],*b['ids']],'different wide history')
        confirmed = view['uncertainty']['labels']['combined']=='quiet' or wide.recheck(
            wide.signed.reconstruct(d),view)
        missing = local.missing(d['cycles']['2']['hold'][k])
    return dict(ids=b['ids'],reference=ref,stationary=motion['bracket'],missing=missing,
                confirmed=confirmed,banks=eye.channels(b,True),both=eye.channels(b,motion['bracket']))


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
            cache[key] = eye.observe(anchors,now,single['reply'],np.asarray(a['u']),np.asarray(a['v']))
        rec = cache[key]
        check(rec['images']==ids and d[k]['steps']==t,'changed optical exposure')
        other = bilateral(g,n,k,d,image,a)
        both = bool(other and other['both'] and rec['accepted'])
        values[k] = dict(rec,wide=other,joint=both,candidate=bool(both and other['confirmed'] and other['missing']))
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
                w = x['wide']
                paired = g in banks.PINS and k in list(banks.schedule()[g][n])[1:]
                check(not x['authority'] and len(set(x['images']))==3 and x['tick']==slots[g][n][k]
                      and list(x['actual'])==list(material.STATIONS) and paired==(w is not None)
                      and (not paired or (w['ids'][2]==x['images'][2] and len(set(w['ids']))==4 and
                          w['both']==(w['banks'] and w['stationary']))),'different exposure')
                if x['stations']:
                    check(x['summary']==eye.eye.reduce_rows(x['stations']) and
                          [s['row'] for s in x['stations']]==x['rows'],'changed support')
                if x['accepted']:
                    check(x['summary']['normal'] and all(x[key] for key in
                          ('visible','identity','contours','agree')) and all(z['action']=='in_band' and
                          z['rows']==x['rows'] for z in x['widths']) and x['current']['measurement']==x['widths'][0]
                          and (not x['direct']['distinct'] or x['direct']['normal']),'improper local approval')
                check(x['joint']==bool(w and w['both'] and x['accepted']) and
                      x['candidate']==bool(x['joint'] and w['confirmed'] and w['missing']),'missing veto')
                bad = any(z['action']!='in_band' for z in x['actual'].values())
                tests.append((g,x,bad))
    groups = {}
    for name,cases in (('ordinary',(CONTROL,)),('nominal',section.deeper.GROUPS),('symmetric',(run.ID,)),
                       ('reserved',(study.ID,)),('challenge',PROBES),('all',slots)):
        batch = [(x,b) for g,x,b in tests if g in cases]
        stats = {}
        for test in ('accepted','banks','stationary','both','joint','candidate'):
            values = [b for x,b in batch if x.get(test,(x['wide'] or {}).get(test))]
            stats[test] = dict(positive=len(values),false=sum(values))
        groups[name] = dict(n=len(batch),unique=len({tuple(x['images']) for x,b in batch}),
            geometries=len({x['geometry'] for x,b in batch}),adverse=sum(b for x,b in batch),
            paired=sum(x['wide'] is not None for x,b in batch),results=stats)
    s = groups['all']
    good = (s['paired']==24 and s['results']['joint']['false']==0 and
            groups['reserved']['results']['candidate']['positive']==2)
    return dict(groups=groups,screen=good,authority=False,qualification=False,independent_trials=0)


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
