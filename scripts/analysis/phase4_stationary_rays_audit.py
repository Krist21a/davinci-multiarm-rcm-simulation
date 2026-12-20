"""Cross-stage characterization of camera-fixed depth sampling. No command path."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_rim_reversal as stress
import phase4_rim_pair as previous
import phase4_stationary_rays as eye
from phase4_flank_stability_audit import ORDINARY,RAW
from phase4_rim_pair import (ROOT,HOME,DATA,read,sha,emit,check,lock,SLOTS,material,image,evidence,
                             NEAR,CONFIRM,END,POST,PARK,run,identities)

ID = 'phase4_stationary_rays_v1'
OUT = DATA/ID
PINS = {stress.ID:'fc0ff3ad8c73b3a8fac3ff43a1cbb3ca2913c9d7701a3dc5d4671f0f664fc1c4',
        previous.ID:'18a7f65bccbc6e42b5dba4ca880dfc7844b0aa1bed9338dba9b571541f01aeee'}


def schedule():
    return {**stress.schedule(),ORDINARY:{n:[479] for n in SLOTS},
            run.ID:{n:([604] if n in SLOTS[2:] else []) for n in SLOTS}}


def plan():
    for module in (previous,stress):
        p = module.OUT
        check(sha(p/'summary.json')==PINS[module.ID]==sha(HOME/module.ID/'summary.json')
              and sha(p/'lock.json')==read(p/'summary.json')['lock'] and read(p/'lock.json')==lock(p)
              and read(p/'start.json')==module.plan(),'different paired evidence')
    check(sha(DATA/ORDINARY/'lock.json')==RAW[ORDINARY]==sha(HOME/ORDINARY/'lock.json'),'changed controls')
    files = [Path(__file__),*(Path(m.__file__) for m in (stress,previous,eye,eye.tracking,
             eye.tracking.local,eye.optics,eye.optics.eye,eye.optics.agreement,eye.optics.support,material))]
    return dict(id=ID,parents=PINS,slots=schedule(),ordinary=RAW[ORDINARY],authority=False,qualification=False,
                independent_trials=0,inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                design='Re-evaluate both the prior and new depth planes along the original angular '
                'coordinates. Use every previously verified row. Require face-centre validity and at '
                'most 0.12 mm among the old, remeasured and current outer positions per row. Keep the '
                'current direct inner readings and original visibility, uniqueness and width checks. '
                'Four V16 stationary controls, all 77 second-park calibration pairs, two large-relaxation '
                'target views and two explicit earlier refusals. For the latter require original wide, '
                'surface and pure missing gates. Separate support alone from the joint stationary check '
                'on every calibration pair. Require both targets, no joint adverse readings and no joint '
                'admissions during displacement. This is retrospective, not a new trial or authorization.')


def measure(g,n,ticks,prior):
    p = DATA/g
    files = read(p/'lock.json')
    folder = p/n
    d = read(evidence(folder,files,'run.json'))
    if not ticks:
        check(NEAR not in d and not prior['reached'],'unreported stop')
        return []
    def frame(k):
        return image(folder,files,k,d[k]['digest'])
    second = g in stress.PINS
    key = 'second_park' if second else NEAR
    held = d['hold'] if second else d['cycles']['3']['hold']
    start = held[key]
    old = frame(key)
    check(identities(old)==(d[key]['digest'],start['ids'][1]) and start['timing']['functional']
          and d[key]['steps']==(353 if second else ticks[0]-1),'unbound source')
    refs = {'arrival':d['hold']['arrival']['reply']}
    if g==run.ID:
        check(prior['reached'] and d[NEAR]['consumed'] and d['rim_evidence'][NEAR]['accepted'] and
              prior['images']==[d[k]['digest'] for k in (NEAR,END,CONFIRM)],'unconfirmed previous view')
        refs.update({k:d['cycles']['2']['hold'][k]['reply']['current'] for k in (END,POST,PARK)})
    refs[key] = start['reply']['current']
    group = []
    for i,t in enumerate(ticks):
        k = 'recovery_'+str(i) if second else CONFIRM
        event = d[k]['event'] if second else held[k]
        current = frame(k)
        check(t==d[k]['steps'] and identities(current)==(d[k]['digest'],event['ids'][1])
              and (second or d[k]['q']==d[key]['q'] and d[k]['jaws']==d[key]['jaws']),'different exposure')
        direct = event['reply']['current'] if second else event['supplement']['direct']
        result = eye.observe(old,current,refs,direct)
        gate = None
        if second:
            ctl = prior[i]
            check(result['images']==ctl['images'][1:3] and ctl['tick']==t,'unpaired reversal')
            gate = bool(ctl['surface'] and ctl['shafts']['bracket'])
        elif g==run.ID:
            check(previous.prior.missing(event) and not d[k]['consumed'],'conflict or old approval')
            gate = bool(prior['wide'] and prior['surface'])
        group.append(dict(tick=t,base=d[key]['steps'],test=result,gate=gate))
    return group


def predict(cfg):
    controls = read(stress.OUT/'predictions.json')
    controls[run.ID] = read(previous.OUT/'predictions.json')
    rows = {}
    for g,slots in cfg['slots'].items():
        rows[g] = {n:measure(g,n,ticks,controls.get(g,{}).get(n)) for n,ticks in slots.items()}
        print('observed',g,flush=True)
    check(plan()==cfg,'changed records')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(g,n,seq):
    if not seq:
        return []
    p = DATA/g
    with np.load(evidence(p/n,read(p/'lock.json'),'support.npz'),allow_pickle=False) as z:
        nodes,tcp = z['nodes'],z['tcp']
    for r in seq:
        i,j = r['base']-1,r['tick']-1
        travel = 1000.*np.linalg.norm(tcp[i:j+1,:,:,3]-tcp[i,:,:,3],axis=2)
        r.update(loaded=material.spans(nodes[143],nodes[j]),relative=material.spans(nodes[i],nodes[j]),
                 history=sha256(nodes[143:j+1].tobytes()).hexdigest(),
                 excursion=bool(travel[-1].max()>.001),moved=bool(travel.max()>.001))
    return seq


def summarize(rows):
    slots = schedule()
    check(list(rows)==list(slots),'missing cohort')
    groups = {k:[] for k in ('stationary','excursion','returned','ordinary','candidate')}
    for g,batch in rows.items():
        check(list(batch)==list(slots[g]),'missing slot')
        for n,seq in batch.items():
            check([r['tick'] for r in seq]==slots[g][n],'different call order')
            for r in seq:
                s = r['test']
                check(len(set(s['images']))==2 and not s['authority'] and
                      (r['gate'] is None)==(g==ORDINARY) and (not r['excursion'] or r['moved']) and
                      [x['row'] for x in s['stations']]==s['rows'] and len(s['rows'])>=3,'different inputs')
                valid = all(x['inner'] and x['hit'] and x['hit']['accepted'] for x in s['stations'])
                check(valid==s['available'] and all(not t['hit'] or t['hit']['accepted']==
                      (max(t['hit']['errors_mm'])<=.12) for t in s['stations']),'changed depth gate')
                passed = bool(valid and s['visible'] and s['aligned'] and s['separate'] and
                              all(s['agreed'].values()) and all(w['action']=='in_band' and w['rows']==s['rows']
                              for w in s['widths'].values()))
                check(passed==s['accepted'],'changed width decision')
                group = 'candidate' if g==run.ID else 'ordinary' if g==ORDINARY else (
                    'excursion' if r['excursion'] else 'returned' if r['moved'] else 'stationary')
                groups[group].append(r)
    def bad(x):
        return any(y['action']!='in_band' for k in ('loaded','relative') for y in x[k].values())
    report = {}
    for key,group in groups.items():
        local = [v for v in group if v['test']['accepted']]
        joint = [v for v in local if v['gate']]
        report[key] = dict(n=len(group),histories=len({r['history'] for r in group}),
            adverse=sum(map(bad,group)),available=sum(r['test']['available'] for r in group),
            local=len(local),local_errors=sum(map(bad,local)),paired=sum(v['gate'] is not None for v in group),
            joint=len(joint),joint_errors=sum(map(bad,joint)))
    passed = report['candidate']['joint']==2 and not report['excursion']['joint'] and not any(
             v['joint_errors'] for v in report.values())
    return dict(groups=report,screen=passed,authority=False,qualification=False,independent_trials=0)


def score(cfg,pin):
    check(pin==sha(OUT/'lock.json') and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==cfg and not (OUT/'scores.json').exists(),'unsealed observations')
    rows = {g:{n:grade(g,n,v) for n,v in batch.items()}
            for g,batch in read(OUT/'predictions.json').items()}
    report = summarize(rows)
    check(plan()==cfg and read(OUT/'lock.json')==lock(OUT),'changed motion records')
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
