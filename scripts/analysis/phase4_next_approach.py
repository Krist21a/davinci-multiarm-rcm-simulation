"""Replay every available two-cut history. Project closed travel only, with no network input."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import run_phase4_second_bite_v2 as exp
import phase4_second_bite_tracking_audit as audit
import phase4_next_stroke as path
from phase4_second_bite_audit import control
from phase4_second_replay import lock
from run_phase4_second_bite_v2 import HOME,DATA,ROOT,read,emit,sha,check,SLOTS

ID = 'phase4_next_approach_v1'
OUT = DATA/ID
BASE = HOME/exp.ID
SOURCE = BASE/'continuation'
PIN = '931ab3b5eff5623cb3d2ece484391a6a4ee0f7104b36aa3cd955081c6a827829'


def registration():
    report = read(SOURCE/'summary.json')
    check(sha(SOURCE/'summary.json')==PIN and report==dict(audit.summarize(read(SOURCE/'scores.json')),
          scores=sha(SOURCE/'scores.json'),lock=sha(SOURCE/'lock.json'),physical=sha(BASE/'lock.json'),
          scorer=sha(Path(audit.__file__)),base_scorer=sha(Path(audit.original.__file__))),
          'changed two-stroke results')
    files = [Path(m.__file__) for m in (path,control,control.policy,path.stage,path.chart_reader,
                                        control.adjustment,exp,audit,audit.replay)]
    return dict(id=ID,slots=SLOTS,prior=PIN,
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in [*files,Path(__file__)]},
                design='Include all four histories. Reproduce actual closed approaches and second '
                       'stroke proposals on recorded images before evaluating row five. For each new '
                       'closed approach require two distinct fresh WORK views, the same observed prefix, '
                       'a common closed pose and clearance along 16 samples. Independently check geometry, '
                       'direction and clearance against the two actual parked states only after locking '
                       'predictions. Missing views are not proposals. No near image extrapolation, paired '
                       'review, motion, third bite, authority or qualification.')


def predict():
    plan = registration()
    batch,_,observed = audit.replay.verify(exp,read(SOURCE/'summary.json')['lock'])
    constants = exp.first.reach.constants()
    station,settings = batch['station'],batch['binding']['settings']
    rows = {}
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    for n in SLOTS:
        log = read(exp.OUT/n/'run.json')
        views = observed[n]['landmarks']
        def inputs(pair):
            return [views[k] for k in pair],[log[k] for k in pair]
        record = rows[n] = dict(previous=False,stroke=False,available=all(k in views for k in control.POST))
        if log['continuation'].get('issued'):
            prior = path.approach(*inputs(('post','park')),station,*constants[:2])
            check(prior['prefix']==3 and all(prior[k]==log['continuation']['plan'][k]
                  for k in ('goal_q','start_q','travel_mm','min_clearance_mm','digests')),
                  'different first approach')
            record['previous'] = True
            if log['adjustment']['confirmed']:
                ref = control.adjustment.reference.reference(log['observations']['settled'],station)
                closed = path.near(prior,*inputs(control.NEAR),station,*constants,settings,ref)
                proof = log['follow']['proof']
                check(closed['goal_q']==proof['q'] and closed['candidates'][-1]['hypothetical_q']==proof['end_q'],
                      'different second stroke')
                record['stroke'] = True
        if record['available']:
            try:
                candidate = path.approach(*inputs(control.POST),station,*constants[:2])
                check(candidate['prefix']==5,'no row five pair')
                record['plan'] = candidate
            except ValueError as exc:
                record['refusal'] = str(exc)
    check(registration()==plan,'changed source')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print(sha(OUT/'lock.json'),flush=True)


def summarize(rows):
    check(list(rows)==SLOTS,'missing history')
    prior = read(SOURCE/'scores.json')
    for n,r in rows.items():
        confirmed = prior[n]
        check(r['previous']==confirmed['path']['approached'] and r['stroke']==confirmed['path']['confirmed']
              and r['available']==all(k in confirmed['targets'] for k in control.POST)
              and int('refusal' in r)+int('plan' in r)==int(r['available'])
              and ('plan' in r)==('geometry' in r),'inconsistent availability')
        if 'plan' in r:
            item = r['plan']
            check(item['digests']==[confirmed['targets'][k]['digest'] for k in control.POST]
                  and item['prefix']==5 and len(r['geometry'])==2 and item['steps']==353
                  and 0.<item['travel_mm']<13. and item['min_clearance_mm']>=.4,'wrong post-bite view')
        check(r['corroborated']==bool('plan' in r and confirmed['verified'] and all(
              x['ok'] and x['aligned'] and x['min_clearance_mm']>=.4 for x in r['geometry'])),
              'unsupported approach')
    count = lambda key:sum(bool(r.get(key)) for r in rows.values())
    return dict(slots=len(rows),reproduced_approaches=count('previous'),reproduced_strokes=count('stroke'),
                available=count('available'),proposed=count('plan'),corroborated=count('corroborated'),
                unsupported=count('plan')-count('corroborated'),actual_third_bites=0,
                refusals={n:r['refusal'] for n,r in rows.items() if 'refusal' in r},
                online=False,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==registration(),'unverified proposals')
    rows = read(OUT/'predictions.json')
    prior,files = read(SOURCE/'scores.json'),read(BASE/'lock.json')
    model = exp.first.reach.constants()[0]
    for name,r in rows.items():
        r['corroborated'] = False
        if 'plan' not in r:
            continue
        p = r['plan']
        source = exp.OUT/name/'support.npz'
        check(sha(source)==files[name+'/support.npz'],'changed observed states')
        with np.load(source,allow_pickle=False) as z:
            nodes,u,v = z['nodes'],z['u'],z['v']
        check(len(nodes)==p['steps']==353,'wrong physical history')
        arc = [model.pose(q) for q in np.linspace(p['start_q'],p['goal_q'],16)]
        results = r['geometry'] = []
        for step in control.STEPS[-2:]:
            front = nodes[step-1,5,11:13].mean(0)
            initial = path.stage.geometry(model,arc[-1],front,u,v)
            direction = path.stage.alignment(model,arc[-1],front,u,v)
            gap = min(path.clearance(model,pose,front,v) for pose in arc)
            results.append(dict(step=step,ok=bool(initial['ok']),aligned=bool(direction['admissible']),
                                min_clearance_mm=gap))
        r['corroborated'] = bool(prior[name]['verified'] and all(
            x['ok'] and x['aligned'] and x['min_clearance_mm']>=.4 for x in results))
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected locked proposals')
        score(sys.argv[2])
