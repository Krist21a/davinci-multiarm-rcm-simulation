"""Two-sided common-ray comparison on original frames, without any resume authority."""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_across_cut_rows as parent
import phase4_reciprocal_chords as eye
from phase4_stationary_rays_audit import ORDINARY,RAW
from phase4_across_cut_rows import (run,ROOT,HOME,DATA,read,sha,emit,check,lock,SLOTS,image,evidence,
                                     physical,ANCHORS,END,APPROACH,TICKS,SCHEDULE)

ID = 'phase4_reciprocal_chords_v1'
OUT = DATA/ID
PIN = '9e727b784cc5f21c778040979a73d5e1c9e97595131ee633462bfd8ef6f022b3'
AFTER = ('fourth_post','fourth_park')
CONFIRM = ANCHORS[-1]


def plan():
    p = parent.OUT
    check(sha(p/'summary.json')==PIN==sha(HOME/parent.ID/'summary.json')
          and read(p/'start.json')==parent.plan() and lock(p)==read(p/'lock.json')
          and sha(p/'lock.json')==read(p/'summary.json')['lock']
          and sha(DATA/ORDINARY/'lock.json')==RAW[ORDINARY]==sha(HOME/ORDINARY/'lock.json'),
          'changed evidence')
    files = [Path(__file__),*(Path(m.__file__) for m in
             (parent,physical,eye,eye.eye,eye.tracking,eye.tracking.local,eye.optics.agreement))]
    cases = {ORDINARY:{n:dict(zip((*APPROACH,*AFTER),(494,495,498,513,566,567),strict=True))
                       for n in SLOTS},run.ID:{n:dict(zip(APPROACH[:c],TICKS[:c],strict=True))
                                              for n,c in SCHEDULE.items()}}
    return dict(id=ID,parent=PIN,slots=cases,authority=False,qualification=False,independent_trials=0,
        inputs={f.relative_to(ROOT).as_posix():sha(f) for f in files},
        design='Retrospective only. Keep current rows, individual inner measurements and two original '
        'sources of angular positions. Compare third arrival versus fourth stage, settled, open and '
        'arrival. Require new fits at both times and original identity and metric gates, also report '
        'fits before identity checks. Include ordinary and post-cut controls, both actual stops, '
        'and zero-depth ablations. Never infer the safety of a release from a correct local reading.')


def blind(frame):
    return frame[0],np.zeros_like(frame[1]),np.zeros_like(frame[2])


def observe(g,n,slots):
    p = DATA/g
    files = read(p/'lock.json')
    d = read(evidence(p/n,files,'run.json'))
    if not slots:
        check(not any(k in d for k in APPROACH),'unregistered continuation')
        return {}
    def frame(k):
        return image(p/n,files,k,d[k]['digest'])
    first = frame(END)
    h = d['cycles']['3']['hold']
    prior = d['cycles']['2']['hold'][END]['reply']['current']
    near = h[CONFIRM]['reply']['current']
    out = {}
    for k,t in slots.items():
        now = h[k]['history_check']['result']['current'] if g==run.ID else h[k]['reply']['current']
        a = frame(k)
        x = eye.observe(first,a,prior,near,now)
        check(x['images']==[d[j]['digest'] for j in (END,k)] and d[k]['steps']==t,'changed pair')
        if g==run.ID:
            check(x['baseline']==h[k]['history_check']['result']['widths'][END],'changed width')
        masked = 0
        for u,v in [(blind(first),a),(first,blind(a))]:
            for seed in (prior,near):
                q = eye.paired(u,v,eye.points(prior),eye.points(now),x['rows'],eye.points(seed))
                check(q['width'] is None and not q['accepted'],'unobserved depth')
                masked += 1
        out[k] = dict(x,tick=t,start=d[END]['steps'],masked=masked)
    return out


def predict(cfg):
    rows = {}
    for g,b in cfg['slots'].items():
        rows[g] = {n:observe(g,n,v) for n,v in b.items()}
    check(plan()==cfg,'changed recordings')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(rows):
    for g,b in rows.items():
        files = read(DATA/g/'lock.json')
        for n,seq in b.items():
            if not seq:
                continue
            with np.load(evidence(DATA/g/n,files,'support.npz'),allow_pickle=False) as z:
                nodes = z['nodes']
            for k,r in seq.items():
                methods = dict(baseline=r['baseline'],**{j:v['width'] for j,v in r['methods'].items()})
                r['physical'] = {j:physical.grade(m,nodes[r['start']-1],nodes[r['tick']-1]) if m else None
                                 for j,m in methods.items()}
    return rows


def summarize(rows,slots):
    check(list(rows)==list(slots),'missing group')
    groups = {k:[] for k in ('ordinary','post','advanced','stopped')}
    for g,b in rows.items():
        check(list(b)==list(SLOTS),'missing control')
        for n,seq in b.items():
            check({k:r['tick'] for k,r in seq.items()}==slots[g][n],'incorrect timing')
            for k,r in seq.items():
                check(r['masked']==4 and not r['authority'] and
                      r['both']==all(v['accepted'] for v in r['methods'].values()),'missing negative')
                if g==run.ID:
                    group = 'stopped' if k==list(seq)[-1] else 'advanced'
                else:
                    group = 'post' if k in AFTER else 'ordinary'
                groups[group].append(r)
    stats = {}
    for g,seq in groups.items():
        record = stats[g] = dict(n=len(seq),both=sum(x['both'] for x in seq))
        for m in ('baseline','before','near'):
            pairs = [(x,x['physical'][m]) for x in seq if x['physical'][m]]
            valid = [(x,v) for x,v in pairs if (m=='baseline' and x['baseline']['rows']==x['rows'])
                     or (m!='baseline' and x['methods'][m]['identity'])]
            record[m] = dict(fits=len(pairs),valid=len(valid),
                mae_mm=float(np.mean([abs(v['error_mm']) for _,v in valid])) if valid else None,
                mismatch=sum(not v['agrees'] for _,v in valid),
                false_normal=sum(v['action']!='in_band' and not v['agrees'] and (
                    x['baseline'] if m=='baseline' else x['methods'][m]['width'])['action']=='in_band'
                    for x,v in valid))
    return dict(groups=stats,negative=4*sum(map(len,groups.values())),authority=False,
                qualification=False,independent_trials=0)


def score(cfg,pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT) and read(OUT/'start.json')==cfg
          and not (OUT/'scores.json').exists(),'unsealed or repeated score')
    rows = grade(read(OUT/'predictions.json'))
    s = summarize(rows,cfg['slots'])
    check(plan()==cfg and read(OUT/'lock.json')==lock(OUT),'changed inputs')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(s,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    cfg = plan()
    if sys.argv[1:]==['--predict']:
        predict(cfg)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(cfg,sys.argv[2])
