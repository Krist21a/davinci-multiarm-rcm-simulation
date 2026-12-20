"""Assess metal-free boundaries without allowing a stable contour to imply absolute support."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_fourth_return_transfer as parent
import phase4_native_rim_audit as anchor
import phase4_rim_envelope as eye
from phase4_flank_stability_audit import schedule,RAW,ORDINARY,NO_WIDE,PAIRED,CANDIDATE,TAGS,PROBES
import phase4_flank_stability_audit as bank_surface
from phase4_fourth_return_transfer import (run,dual,POST,PARK,NEXT,evidence,SLOTS,ROOT,HOME,DATA,read,sha,
                                          emit,check,lock,material,image,optics)

ID = 'phase4_rim_envelope_v1'
OUT = DATA/ID
PARENT = 'd5c7763b89716236998bdab32a4f0c2dbd77baeb8f207ed80d6ba1f01ec4ae2b'


def plan():
    p = anchor.OUT
    check(sha(p/'summary.json')==PARENT==sha(HOME/anchor.ID/'summary.json')
          and read(p/'summary.json')['scores']==sha(p/'scores.json')==sha(HOME/anchor.ID/'scores.json')
          and read(p/'summary.json')['lock']==sha(p/'lock.json') and read(p/'lock.json')==lock(p)
          and read(p/'start.json')==anchor.plan(),'changed cohorts')
    files = [Path(__file__),*(Path(m.__file__) for m in (anchor,eye,eye.rim,eye.surface,eye.local,dual,material))]
    return dict(id=ID,parent=PARENT,slots=schedule(),inputs={p.relative_to(ROOT).as_posix():sha(p)
                for p in files},authority=False,qualification=False,independent_trials=0,
        design='Retrospective development screen following the rigid and occupancy studies. No fit or '
        'pixel exclusion. Convert each raw symmetric maximum across all visible edge samples to '
        'projected displacement with the optical pitch, reserving one extra pixel for the two '
        'half-pixel measurements. Apply the existing 0.12 mm displacement envelope on each side, '
        'each interface and both comparisons. Retain the independent normal surface measurement, '
        'shaft stationarity, local and wide evidence. Never use projected motion to infer absolute '
        'support. Require both candidates, no joint adverse decisions and no surface acceptance '
        'across a cut. Not a new validation population.')


def observe(g,n,seq,frozen):
    folder = DATA/g/n
    files = read(folder.parent/'lock.json')
    d = read(evidence(folder,files,'run.json'))
    if not seq:
        check(NEXT not in d and POST not in d,'missing target')
        return {}
    a = d['observations']['arrival']['call']['result']
    check(a['digest']==d['observations']['arrival']['digest'] and a['bound'] and a['observed']
          and d[POST]['steps']+1==d[PARK]['steps']==(588 if g==CANDIDATE else 463),'unbound return')
    def frame(k):
        return image(folder,files,k,d[k]['digest'])
    refs = [frame(j) for j in (POST,PARK)]
    rows = {}
    for k,t in seq.items():
        rec = eye.observe(refs,frame(k),a)
        check(d[k]['steps']==t and rec['images']==[d[j]['digest'] for j in (POST,PARK,k)],'unbound image')
        old = frozen[k]
        check(old['images']==rec['images'] and not old['authority'],'different comparison')
        normal = old['normal']
        readings = read(bank_surface.OUT/'predictions.json')[g][n][k]
        check(eye.verify(rec,readings)==(normal and rec['votes']['stable']),'normal drift')
        rows[k] = dict(rec,witness=old['witness'],normal=normal)
    return rows


def predict(cfg):
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    rows = {}
    frozen = read(anchor.OUT/'predictions.json')
    for g,cohort in cfg['slots'].items():
        rows[g] = {n:observe(g,n,s,frozen[g][n]) for n,s in cohort.items()}
        print('read',g,flush=True)
    check(plan()==cfg,'changed optical inputs')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(g,n,seq):
    if not seq:
        return seq
    p = DATA/g
    files = read(p/'lock.json')
    d = read(evidence(p/n,files,'run.json'))
    park = d[PARK]['steps']-1
    with np.load(evidence(p/n,files,'support.npz'),allow_pickle=False) as z:
        nodes = z['nodes']
    for k,x in seq.items():
        t = d[k]['steps']-1
        x.update(tick=t+1,relative=material.spans(nodes[park],nodes[t]),loaded=material.spans(nodes[143],nodes[t]),
                 history=sha256(nodes[[143,park-1,park,t]].tobytes()).hexdigest())
    return seq


def summarize(data):
    slots = schedule()
    check(list(data)==list(slots),'missing cohort')
    groups = {k:[] for k in ('ordinary','after_cut','challenge','paired_challenge','candidate')}
    for g,batch in data.items():
        check(list(batch)==list(slots[g]),'missing trial')
        for n,seq in batch.items():
            check(list(seq)==list(slots[g][n]),'missing exposure')
            for k,x in seq.items():
                w = x['witness']
                tests = eye.evaluate(x['levels'],x['scale'],x['pitch'])
                check(x['tick']==slots[g][n][k] and not x['authority'] and tests==x['votes'] and
                      len(set(x['images']))==3 and (w is None)==(g in (NO_WIDE,ORDINARY)) and
                      list(x['loaded'])==list(x['relative'])==list(material.STATIONS),'changed input')
                votes = dict(tests['layers'],both=tests['stable'],surface=tests['stable'] and x['normal'],
                    joint=bool(tests['stable'] and x['normal'] and w and all(w.values())))
                labels = [gkey for gkey,ok in [('ordinary',g==ORDINARY and k in TAGS[:6]),
                          ('after_cut',g==ORDINARY and k in TAGS[6:]),('challenge',g in PROBES),
                          ('paired_challenge',g in PAIRED),('candidate',g==CANDIDATE)] if ok]
                for label in labels:
                    groups[label].append((x,votes))
    report = {}
    for k,group in groups.items():
        bad = lambda x,f:any(z['action']!='in_band' for z in x[f].values())
        metrics = {}
        for v in (*eye.LEVELS,'both','surface','joint'):
            selected = [x for x,tests in group if tests[v]]
            metrics[v] = dict(positive=len(selected),false_loaded=sum(bad(x,'loaded') for x in selected),
                               false_relative=sum(bad(x,'relative') for x in selected))
        report[k] = dict(n=len(group),coverage=sum(all(len(c)>=3 for c in x['votes']['shared'].values()) for x,v in group),
            images=len({tuple(x['images']) for x,v in group}),histories=len({x['history'] for x,v in group}),
            adverse=sum(bad(x,'loaded') for x,v in group),metrics=metrics)
    ok = (report['candidate']['metrics']['joint']['positive']==2 and report['after_cut']['metrics']['surface']['positive']==0 and all(
          report[g]['metrics']['joint']['false_loaded']==report[g]['metrics']['joint']['false_relative']==0
          for g in ('candidate','paired_challenge')))
    return dict(groups=report,screen=ok,authority=False,qualification=False,independent_trials=0)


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
