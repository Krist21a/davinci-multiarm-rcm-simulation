"""Retrospective hard negatives and return-to-park evidence. No release or cutting authority."""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_passive_banks as eye
import phase4_passive_challenge_audit as stress
import phase4_sites_resume as live
from phase4_passive_challenge_audit import ROOT,HOME,DATA,read,sha,emit,check,dual,material,lock,trial
from phase4_sites_resume import stationary,optics,RETURNS,ANCHORS,CLOSED,OPEN

ID = 'phase4_passive_joint_v1'
OUT = DATA/ID
REV = stress.control.earlier.stress
FRAMES = (*RETURNS,*ANCHORS,*CLOSED,*OPEN)
T = 'fourth_post'
PINS = {stress.ID:'8877e9bf28669936888930409b4e2483158faa64d8f901039d770f8de616caaf',stress.parent.ID:'ff2fd1bb7a5d0e8678e0833f8f20e7fdf4623c491939084dd1d98bf0e6f1f3fa',
        REV.ID:'fc0ff3ad8c73b3a8fac3ff43a1cbb3ca2913c9d7701a3dc5d4671f0f664fc1c4'}
TARGET = '9be0368b6693c7a14a133bb76083896b272879cd1835974d89baac8cf6787967'


def plan():
    for g,pin in PINS.items():
        p = DATA/g
        s = read(p/'summary.json')
        check(sha(p/'summary.json')==pin==sha(HOME/g/'summary.json') and
              s['lock']==sha(p/'lock.json') and read(p/'lock.json')==lock(p)
              and s['scores']==sha(p/'scores.json')==sha(HOME/g/'scores.json'),'different controls')
    p = trial.OUT
    check(sha(p/'dual/summary.json')==TARGET and sha(trial.SPEC)==trial.PIN and
          sha(p/'lock.json')==stress.parent.SOURCE and sha(p/'dual/scores.json')==
          read(p/'dual/summary.json')['scores'],'unsealed return')
    files = read(p/'lock.json')
    target = [n for n in stress.control.SLOTS if n+'/'+T+'.npz' in files]
    cfg = read(stress.OUT/'start.json')
    check(all(sha(DATA/g/'lock.json')==v for g,v in cfg['pins'].items()),'changed images')
    paths = [Path(__file__),trial.SPEC,*(Path(m.__file__) for m in
            (stress,REV,dual,live,live.live.fixed,stationary,eye,eye.rays,eye.ray,eye.bank,
             eye.bank.aperture,eye.bank.transfer,optics.peak,optics.support))]
    return dict(id=ID,pins=PINS,target=target,acquisition=stress.parent.SOURCE,scores=TARGET,
        slots=cfg['slots'],inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
        authority=False,qualification=False,independent_trials=0,
        design='Retrospective. All 113 second return controls, 19 without wide checks stay missing. '
        'Intersect frozen passive footprints with the original wide shaft bracket. This is a necessary '
        'condition only. Require zero missed pulls or actual motion on joint reads. Require both new '
        'first passive returns to pass nearest native, all-ray bounds, direct quiet, two-sided no-pull '
        'and full in-band across raw and monotone contour and texture and all three slit lengths, '
        'plus nine stationary checks. Do not use to confirm topology or grant release.')


def measure(g,n,records,archive):
    p = DATA/g
    f = read(p/'lock.json')
    d = read(dual.evidence(p/n,f,'run.json'))
    axis = d['observations']['arrival']['call']['result']['u']
    def img(k):
        return dual.image(p/n,f,k,d[k]['digest'])
    out = {}
    for i,(k,v) in enumerate(records.items()):
        check(v['images']==[d[t]['digest'] for t in (*stress.KEYS,k)] and v['tick']==d[k]['steps'],
              'different local image')
        if g==trial.ID:
            a,b = 'split_wide_0',d['dual_evidence'][k]['wide']
        else:
            a,b = REV.WIDE,'field_'+str(i+1)
        stable = None
        if b in d:
            for j,h in ((a,'second_park'),(b,k)):
                w = d[j].get('instant',d[j])
                check(w.get('tick',w.get('steps'))==d[h]['steps'] and w['stamp']==d[h]['stamp'],
                      'unsynchronized shaft')
            if g==trial.ID:
                raw = optics.peak.observe(img(a),img(b),np.asarray(axis))
            else:
                raw = archive[g][n][i]['shafts']
            stable = stationary.stable(raw,[d[j]['digest'] for j in (a,b)],axis)
        out[k] = dict(tick=v['tick'],local=v['passive'],stable=stable,joint=bool(stable and v['passive']))
    return out


def target(n):
    p = trial.OUT
    f = read(p/'lock.json')
    d = read(dual.evidence(p/n,f,'run.json'))
    held = d['cycles']['3']['hold']
    a = d['observations']['arrival']['call']['result']
    last = d['dual_evidence'][d['recovery']['observed'][-1]]['wide']
    keys = (last,*('dual_'+k for k in FRAMES))
    frames = {k:dual.image(p/n,f,k,d[k]['digest']) for k in
              ('second_park','split_wide_0',RETURNS[-1],OPEN[-1],T,'dual_'+T,*keys)}
    loaded = dual.image(p/n,f,'arrival',a['digest'])
    origins = [(frames[j],d['cycles'][c]['hold'][j]['reply']['current'])
               for j,c in ((RETURNS[-1],'2'),(OPEN[-1],'3'))]
    old = held[T]
    check(not old['passive']['accepted'] and live.prior.missing(dict(old,timing=old['active_test'])),
          'different terminal refusal')
    test = eye.local(old['initial_reply'],origins,frames[T],old['supplement']['direct'])
    view = live.live.fixed.measure_pair(d,frames,loaded,T,read(trial.SPEC)['return_models'])
    family = eye.compare(view,frames[T],a)
    motion = {k:optics.peak.observe(frames[k],frames['dual_'+T],np.asarray(a['u'])) for k in keys}
    stationary_flags = {k:stationary.stable(r,[d[j]['digest'] for j in (k,'dual_'+T)],a['u'])
                        for k,r in motion.items()}
    return dict(test=test,view=view,family=family,flags=stationary_flags,motion=motion,tick=d[T]['steps'],
                accepted=bool(test['accepted'] and family['accepted'] and all(stationary_flags.values())))


def predict(cfg):
    archive = read(REV.OUT/'predictions.json')
    source = read(stress.OUT/'predictions.json')
    controls = {g:{n:measure(g,n,s,archive) for n,s in b.items()} for g,b in source.items()}
    result = dict(controls=controls,targets={n:target(n) for n in cfg['target']})
    check(plan()==cfg,'changed inputs')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',result)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(pred):
    old = read(stress.OUT/'scores.json')
    for g,b in pred['controls'].items():
        for n,h in b.items():
            for k,v in h.items():
                q = old[g][n][k]
                check(q['passive']==v['local'] and q['tick']==v['tick'],'different challenge')
                pull = any(x['action']=='would_pull' for s in ('loaded','change') for x in q[s].values())
                v.update(pull=pull,stationary=q['stationary'])
    scores = read(trial.OUT/'dual/scores.json')
    for n,v in pred['targets'].items():
        row = scores[n]['rows'][-1]
        check(row['tick']==v['tick'] and row['tag']==T and not row['consumed'] and
              v['test']['test']['images'][-1]==row['images'][0] and
              v['view']['view']['images'][-2:]==row['images'],'unmatched return')
        v.update(loaded=row['loaded'],state=row['geometry'])
        del v['view'],v['motion']
    return pred


def summarize(rows,cfg):
    controls = rows['controls']
    check({g:{n:{k:v['tick'] for k,v in h.items()} for n,h in b.items()} for g,b in controls.items()}
          ==cfg['slots'] and list(rows['targets'])==cfg['target'],'incomplete observations')
    seq = [v for b in controls.values() for h in b.values() for v in h.values()]
    check(all(v['joint']==bool(v['stable'] and v['local']) for v in seq),'altered motion')
    targets = list(rows['targets'].values())
    for q in targets:
        family = q['family']
        check(len(q['flags'])==9 and family['accepted']==bool(family['shape'] and family['quiet']
              and eye.passive(family['fits'])) and q['accepted']==bool(q['test']['accepted'] and
              family['accepted'] and all(q['flags'].values())),'changed joint measurement')
    misses = sum(v['joint'] and (v['pull'] or not v['stationary']) for v in seq)
    ok = sum(v['accepted'] and v['loaded']['full']['action']=='in_band' and
             all(x['action'] in ('in_band','overstretch_veto') for x in v['loaded'].values()) for v in targets)
    return dict(controls=len(seq),wide=sum(v['stable'] is not None for v in seq),pull=sum(v['pull'] for v in seq),
        local=sum(v['local'] for v in seq),joint=sum(v['joint'] for v in seq),misses=misses,
        local_misses=sum(v['local'] and v['pull'] for v in seq),targets=len(targets),supported=ok,
        material=len({v['state'] for v in targets}),screen=ok==len(targets)==2 and len(seq)==113 and
        not misses,authority=False,qualification=False,independent_trials=0)


def score(cfg,pin):
    check(pin==sha(OUT/'lock.json') and read(OUT/'start.json')==cfg and lock(OUT)==read(OUT/'lock.json')
          and not (OUT/'scores.json').exists(),'unsealed prediction')
    rows = grade(read(OUT/'predictions.json'))
    summary = summarize(rows,cfg)
    check(plan()==cfg and lock(OUT)==read(OUT/'lock.json'),'changed inputs')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(summary,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    cfg = plan()
    if sys.argv[1:]==['--predict']:
        predict(cfg)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(cfg,sys.argv[2])
