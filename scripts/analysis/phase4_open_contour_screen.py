"""Historical sensitivity of native, independently reobserved inner contours. No motion."""
from pathlib import Path
import sys

import numpy as np

import phase4_arrival_refit_screen as prior
from phase4_arrival_refit_screen import (read,emit,sha,check,lock,ROOT,HOME,DATA,SLOTS,BASE,run,TAGS,END,
                                         still,dual,detector,span)
import phase4_open_contour as eye
from phase4_open_support import material

ID = 'phase4_open_contour_v1'
OUT = DATA/ID
PIN = 'e343dac7f05ead1b8d7ab85dcd86f9076206ee9423f7dc68dc33cf5bb60c4d7b'
NEAR = TAGS[:2]


def plan():
    p = prior.OUT
    check(sha(p/'summary.json')==PIN==sha(HOME/prior.ID/'summary.json') and
          read(p/'start.json')==prior.plan() and read(p/'lock.json')==lock(p)
          and sha(p/'scores.json')==read(p/'summary.json')['scores'],'changed paired depths')
    files = [Path(__file__),*(Path(m.__file__) for m in (prior,eye,eye.tracking,eye.local,
             sys.modules[eye.span.__module__],sys.modules[eye.ray.__module__]))]
    return dict(id=ID,previous=PIN,methods=list(eye.MODES),scales=list(eye.SCALES),
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        authority=False,qualification=False,independent_trials=0,
        design='Two previously reviewed open endpoints, all five references each. All 34 frozen '
        'distinct closed controls against both approach views with no new recovery of missing rows. '
        'Report original, outer plane refit and masked contour registration. Use both existing radii '
        'and reverse tests on native face and wall edges excluding metal. Refit inner depth on both '
        'frames with no carried depth. Require the same rows, the one-pixel agreement, original '
        'loaded and relative span and dispersion tests on both radii. Require both open endpoints, '
        'no loss of previously accepted normal stationary controls, no incorrect quiet or motion '
        'after the old independent optical vetoes. Report unguarded failures separately. '
        'No simultaneous wide at the historical open endpoints, so no action can be granted.')


def observe(g,n,seq,seen):
    p = DATA/g
    files = read(p/'lock.json')
    d = read(dual.evidence(p/n,files,'run.json'))
    original = g==run.ID
    a = d['observations']['arrival']
    def frame(k):
        return dual.image(p/n,files,k,(a if k=='arrival' else d[k])['digest'])
    loaded = frame('arrival'),d['hold']['arrival']['reply']
    axis = a['call']['result']['u']
    held = d['cycles']['2']['hold']
    tags = TAGS[:-1] if original else NEAR
    refs = {k:(frame(k),held[k]['reply']['current']) for k in tags}
    out = {}
    if original:
        e = held[END]
        v = detector.paired(e['initial_reply']['current'],e['adjacent']['reply']['current'])
        v['measurement'] = span(loaded[1],v)
        seq = [dict(tag=END,tick=d[END]['steps'],tracked=dict(current=v))]
    for x in seq:
        k = x['tag']
        eligible = True
        if not original:
            ids = tuple(x['assessment']['images'])
            if ids in seen:
                continue
            seen.add(ids)
            check(ids[0]==a['digest'] and ids[5]==d[k]['digest'],'different exposure')
            eligible = x['assessment']['consistent']
        obs = None
        item = x['tracked'].get('current')
        if item and item['measurement']['rows']:
            obs = eye.compare(loaded,refs,(frame(k),item),axis)
        check(x['tick']==d[k]['steps'] and all(held[t]['timing']['functional'] for t in tags),
              'unverified reference')
        out[g+'/'+n+'/'+k] = dict(source=g,slot=n,tag=k,tick=x['tick'],eligible=eligible,
            images=[a['digest'],*(d[t]['digest'] for t in tags),d[k]['digest']],result=obs)
    return out


def predict(cfg):
    rows,seen = {},set()
    for n in SLOTS:
        rows.update(observe(run.ID,n,None,seen))
    for g,group in read(BASE.OUT/'predictions.json').items():
        for n,seq in group.items():
            rows.update(observe(g,n,seq,seen))
    check(len(seen)==34 and len(rows)==36 and plan()==cfg,'different views')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def assess(obs,nodes,j,ticks):
    def one(m,i=144):
        return still.material.grade(m,nodes[i-1],nodes[j-1]) if m else None
    out = {}
    for k,v in obs['comparisons'].items():
        before = ticks[k]
        out[k] = dict(raw=one(v['raw'],before),outer=one(v['outer'],before),
            tests={name:dict(relative=one(x['relative'],before),loaded=one(x['loaded']))
                   for name,x in v['tests'].items()})
    return dict(raw=one(obs['raw']),outer=one(obs['outer']),comparisons=out)


def verified(grades,mode):
    if not grades:
        return False
    if mode in ('raw','outer'):
        items = [grades[mode],*(v[mode] for v in grades['comparisons'].values())]
    else:
        items = [grades['outer'],*(q[k] for v in grades['comparisons'].values()
                for q in v['tests'].values() for k in ('relative','loaded'))]
    return all(x and x['agrees'] for x in items)


def grade(row):
    p = DATA/row['source']
    n,j = row['slot'],row['tick']
    files = read(p/'lock.json')
    d = read(dual.evidence(p/n,files,'run.json'))
    tags = TAGS[:-1] if row['source']==run.ID else NEAR
    ticks = {k:d[k]['steps'] for k in tags}
    check(row['images']==[d['observations']['arrival']['digest'],*(d[k]['digest'] for k in tags),
          d[row['tag']]['digest']] and d[row['tag']]['steps']==j,'changed source')
    with np.load(dual.evidence(p/n,files,'support.npz'),allow_pickle=False) as f:
        nodes,tcp = f['nodes'],f['tcp']
        grades = assess(row['result'],nodes,j,ticks) if row['result'] else None
        actual = material.spans(nodes[143],nodes[j-1])
        stillness = np.max(np.linalg.norm(tcp[483:j,:,:,3]-tcp[483,:,:,3],axis=2))<=.00001
    return dict(row,grades=grades,stationary=bool(stillness),normal=all(
        v['action']=='in_band' for v in actual.values()))


def summarize(rows):
    opened = [x for x in rows.values() if x['source']==run.ID]
    closed = [x for x in rows.values() if x['source']!=run.ID]
    check(len(rows)==36 and [v['slot'] for v in opened]==list(SLOTS) and
          sum(v['stationary'] and v['normal'] for v in closed)==12 and
          sum(not v['stationary'] for v in closed)==22 and sum(not v['normal'] for v in closed)==17,
          'different sample')
    for q in rows.values():
        r = q['result']
        tags = TAGS[:-1] if q['source']==run.ID else NEAR
        check((r is None)==(q['grades'] is None) and len(set(q['images']))==len(tags)+2 and
              (not r or list(r['comparisons'])==list(tags) and eye.verdict(r)==r['checks']),
              'inconsistent comparison')
    results = {}
    for mode in eye.MODES:
        def ok(q):
            return bool(q['result'] and q['result']['checks'][mode])
        def stats(seq):
            return dict(n=len(seq),moving=sum(not v['stationary'] for v in seq),
                abnormal=sum(not v['normal'] for v in seq),correct=sum(verified(v['grades'],mode) for v in seq))
        local = [x for x in closed if ok(x)]
        accepted = [x for x in local if x['eligible']]
        result = results[mode] = dict(open=stats([x for x in opened if ok(x)]),
                                      closed=stats(local),guarded=stats(accepted))
        result['screen'] = (result['open']==dict(n=2,moving=0,abnormal=0,correct=2)
                             and result['guarded']==dict(n=12,moving=0,abnormal=0,correct=12))
    return dict(results=results,authority=False,qualification=False,independent_trials=0)


def score(pin,cfg):
    check(read(OUT/'start.json')==cfg and sha(OUT/'lock.json')==pin and lock(OUT)==read(OUT/'lock.json')
          and not (OUT/'scores.json').exists(),'different inputs')
    rows = {k:grade(v) for k,v in read(OUT/'predictions.json').items()}
    report = summarize(rows)
    check(cfg==plan() and lock(OUT)==read(OUT/'lock.json'),'changed observations')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    cfg = plan()
    if sys.argv[1:]==['--predict']:
        predict(cfg)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected predictions')
        score(sys.argv[2],cfg)
