"""Passive test of a second stationary cue, including post-action images and active controls."""
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_return_feedback_audit as audit
import run_phase4_return_feedback_v1 as live
import phase4_return_corroboration as observer
from phase4_return_response import ROOT,DATA,HOME,lock,sha,read,emit,check,run,material
from phase4_return_feedback_audit import task,KEY,START,END,MIDPOINT,SLOTS

ID = 'phase4_return_corroboration_v1'
OUT = DATA/ID
PINS = {live.original_cross.ID:read(live.SPEC)['summary'],live.ID:'a4c1f2ddbf3bdfee0c352ee6fd742cb23e97c508f6419facf9bbc3b221ab04cc'}


def plan():
    for g,pin in PINS.items():
        p = HOME/g/'fixture'
        r = read(p/'summary.json')
        check(sha(p/'summary.json')==pin==sha(DATA/g/'fixture/summary.json')
              and sha(p/'scores.json')==r['scores']==sha(DATA/g/'fixture/scores.json')
              and sha(p.parent/'lock.json')==r['physical']==sha(DATA/g/'lock.json')
              and sha(DATA/g/'fixture/lock.json')==r['lock']
              and lock(DATA/g/'fixture')==read(DATA/g/'fixture/lock.json'),'unverified fixture')
    paths = [Path(__file__),live.SPEC,*(Path(m.__file__) for m in (observer,audit,task,task.eye,
             task.eye.peaks,task.eye.aperture,task.eye.aperture.direct,material))]
    return dict(id=ID,parents=PINS,slots=list(SLOTS),inputs={k.relative_to(ROOT).as_posix():sha(k) for k in paths},
        design='Development comparison only. Retain the original opening check and require both of '
        'the original outward indications on each requested side. On an unresolved non-selected '
        'side, test the existing stationary integer peak and zero bracket with the same-side lip '
        'interval including zero. Compare original and seven equally spaced optical levels spanning the same range, '
        'requiring four common readings on the dense grid. Recompute the four archived larger displacements and all eight '
        'middle and end observations of the new feedback batch. Compare to the pre-veto baseline '
        'on both actual grasper sides and the right span. Deny missing depth, missing shaft and '
        'the same ambiguity with an inconsistent lip. Report repeated endpoints separately. '
        'Does not release a veto, authorize motion, turn a stop into a success or identify slip.',
        authority=False,qualification=False,independent_trials=0)


def optical(view,dense):
    known = audit.independent(view) if not dense else None
    proposal = observer.inspect(view)
    for side in ('left','right'):
        missing = deepcopy(view)
        missing['screen']['sides'][side] = dict(observed=False,channels={},center=False,unresolved=False)
        check(not any(observer.inspect(missing)['return_sides']),'missing shaft accepted')
    blank = deepcopy(view)
    blank['increment'].update(opening_mm=None,scatter_mm=None)
    check(not any(observer.inspect(blank)['return_sides']),'incomplete aperture accepted')
    resolved = []
    for i,side in enumerate(('left','right')):
        if proposal['sides'][i]=='still' and view['choice']['sides'][i]=='unknown':
            inconsistent = deepcopy(view)
            inc = inconsistent['increment']
            inc[side+'_mm'] = inc['scatter_mm'][i]+.1
            check(not any(observer.inspect(inconsistent)['return_sides']),'inconsistent edge accepted')
            resolved.append(side)
    complete = (None not in (*view['widths'],view['change']['opening_mm'],view['increment']['opening_mm']))
    if not dense:
        check(known==(complete and 'unknown' not in view['choice']['sides']),'invalid coverage')
    return dict(images=view['images'],complete=complete,old=view['choice'],new=proposal,
                increment=view['increment'],screen=view['screen'],resolved=resolved,negative=3+len(resolved))


def predict(cfg):
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    results = {}
    for g in PINS:
        group = results[g] = {}
        root = DATA/g
        files = read(root/'lock.json')
        for n in SLOTS:
            if g==live.ID:
                views = read(root/'fixture/predictions.json')[n]
                check(list(views)==['middle','end'],'wrong exposures')
            else:
                d = read(audit.source(root/n,files,'run.json'))
                wide = task.wide.KEYS[1]
                frames = {}
                for k in task.keys(KEY,wide):
                    with np.load(audit.source(root/n,files,k+'.npz'),allow_pickle=False) as z:
                        check(z.files==list(task.eye.FIELDS),'invalid packet')
                        frames[k] = tuple(z[q] for q in z.files)
                views = dict(end=task.assess(d,frames,KEY,wide))
            group[n] = {}
            d = read(audit.source(root/n,files,'run.json'))
            result = d['observations']['arrival']['call']['result']
            xyz = np.array(d['hold']['arrival']['reply']['facts']['xyz'])[:,0]
            for k,x in views.items():
                hd = task.MID if k=='middle' else KEY
                pair = []
                for tag in (task.ORIGIN,task.PARK,hd):
                    with np.load(audit.source(root/n,files,tag+'.npz'),allow_pickle=False) as z:
                        check(z.files==list(task.eye.FIELDS),'invalid new exposure')
                        pair.append(tuple(z[q] for q in z.files))
                dense = observer.resample(pair,result,xyz,x)
                group[n][k] = dict(sparse=optical(x,False),dense=optical(dense,True))
            print('read',g,n,flush=True)
    check(cfg==plan(),'changed evidence')
    emit(OUT/'predictions.json',results)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(g,n,views):
    p = DATA/g/n
    files = read(DATA/g/'lock.json')
    with np.load(audit.source(p,files,'support.npz'),allow_pickle=False) as z:
        tcp,u,x = z['tcp'],z['u'],z['nodes']
    d = read(audit.source(p,files,'run.json'))
    rows = {}
    check(list(views)==(['middle','end'] if g==live.ID else ['end']),'wrong views')
    for tag,grids in views.items():
        t = MIDPOINT if tag=='middle' else END
        delta = (tcp[t-1,:,:,3]-tcp[START-1,:,:,3])@u*[-1.,1.]*1000.
        check(len(x)==len(tcp)==END and d['closures']==3 and
              all(min(abs(v),abs(v-(.075 if g==live.ID else .15)))<=.01 for v in delta),'unverified test')
        spans = material.spans(x[143],x[t-1])
        truth = (delta>.01).tolist()
        check((spans['right']['action']=='overstretch_veto')==any(truth)
              and grids['sparse']['images']==grids['dense']['images'],'different condition')
        rows[tag] = dict(physical=delta.tolist(),truth=truth,spans=spans,grids=grids)
    return rows


def summarize(rows,cfg):
    check(list(rows)==list(cfg['parents']) and all(list(q)==cfg['slots'] for q in rows.values()),
          'missing controls')
    counts = {}
    for g,group in rows.items():
        for tag in (('middle','end') if g==live.ID else ('end',)):
            cases = [q[tag] for q in group.values()]
            table = counts[g+'/'+tag] = {}
            for grid in ('sparse','dense'):
                for rule in ('old','new'):
                    matched = missed = false = unknown = wrong = alarms = false_gap = 0
                    for x in cases:
                        q = x['grids'][grid]
                        view = q[rule]
                        truth = x['truth']
                        request = view['return_sides']
                        target = ['out' if a else 'still' for a in truth]
                        check(not view['cut'] and not view['release'] and len(request)==2
                              and (not any(request) or q['complete'] and view['wider']
                                   and 'unknown' not in view['sides']),'unverified motion')
                        exact = q['complete'] and request==truth and view['sides']==target
                        matched += int(exact)
                        missed += int(any(truth) and not any(request))
                        false += int(not any(truth) and any(request))
                        wrong += int(any(request) and request!=truth)
                        unknown += int(not q['complete'] or 'unknown' in view['sides'])
                        alarms += int(any(truth))
                        false_gap += int(not any(truth) and view['wider'])
                    table[grid+'_'+rule] = dict(n=len(cases),alarms=alarms,exact=matched,missed=missed,
                        false=false,wrong=wrong,unknown=unknown,false_gap=false_gap)
    return dict(tests=counts,negative=sum(q['negative'] for group in rows.values() for views in group.values()
                for x in views.values() for q in x['grids'].values()),authority=False,
                qualification=False,independent_trials=0)


def score(cfg,pin):
    check(pin==sha(OUT/'lock.json') and read(OUT/'start.json')==cfg and lock(OUT)==read(OUT/'lock.json')
          and not (OUT/'scores.json').exists(),'unsealed or repeated')
    rows = {g:{n:grade(g,n,v) for n,v in group.items()} for g,group in read(OUT/'predictions.json').items()}
    summary = summarize(rows,cfg)
    check(cfg==plan() and lock(OUT)==read(OUT/'lock.json'),'changed source')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(summary,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    cfg = plan()
    if sys.argv[1:]==['--predict']:
        predict(cfg)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected seal')
        score(cfg,sys.argv[2])
