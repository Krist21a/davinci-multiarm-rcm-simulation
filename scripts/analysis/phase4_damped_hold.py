"""Replay bounded, response-dependent prefixes without using a later exposure to select one."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

import phase4_return_projection as paired
from phase4_return_projection import ROOT,HOME,DATA,KEYS,GROUPS,SLOTS,check,read,sha,emit,lock
import phase4_recovery_response as reference
import phase4_damped_recovery as control
from phase4_recovery_hold import Instant,observed

ID = 'phase4_damped_hold_v1'
OUT = DATA/ID
PINS = {paired.ID:'c99ddb4d6ab6925aaf15872a2c1464a94a1b6cdf0385b684bfed5bbf8f374cf4',reference.ID:'183d1002ab8cea537c153af5f87c83c3d5ad0e71734076f05783b2d3239fe24a'}


def plan():
    for study in (paired,reference):
        p = HOME/study.ID
        check(sha(p/'summary.json')==PINS[study.ID] and read(p/'start.json')==study.plan()
              and sha(p/'start.json')==read(p/'lock.json')['start']
              and read(p/'summary.json')==dict(study.summarize(read(p/'scores.json')),
              scores=sha(p/'scores.json'),lock=sha(p/'lock.json')),'changed reference comparison')
    paths = [Path(__file__),Path(control.__file__),Path(paired.__file__),Path(reference.__file__)]
    paths += [ROOT/'scripts/task'/('phase4_'+m+'.py') for m in
              ('recovery_hold','recovery_confirmation','smooth_support')]
    return dict(id=ID,parents=PINS,groups=GROUPS,sources={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
        design='Development transfer on all V9/V10 slots. Original policy and identical sensor, pair and '
               'rows only. Take the midpoint between the capped original pull and a no-larger inverse '
               'response from the previous acknowledged request and measured reduction above 0.12 mm. '
               'Round to the nearest exact, positive actuator prefix. End replay at the first changed '
               'command. Freeze selections before measuring both local spans and total width at the '
               'actual readback. Require all shortened readbacks in all three bands, no additional '
               'pull, no new direction error and no later frames for a changed path. No motion, '
               'settled observation or independent evidence of closed-loop recovery.')


def choose(events):
    if not events:
        return {}
    start = Instant(0,0,0.,1,True,True,2)
    controller = control.Recovery(next(iter(events.values()))['ids'][0],start)
    rows = {}
    for tag,event in events.items():
        last = controller.last
        view = Instant(last.epoch,last.tick+1,last.stamp+.05,1,True,True,2)
        act,value,_ = observed(event)
        entry = rows[tag] = dict(ids=event['ids'],action=act,value=value)
        try:
            answer = controller.consume(event,view,view)
        except ValueError as exc:
            check(act=='overstretch_veto' and str(exc)=='overstretch after active recovery',
                  'unexpected optical stop')
            entry['veto'] = True
            break
        if answer['transition']!='RECOVER_TENSION':
            check(act=='in_band','changed passive observation')
            continue
        proof = answer['feedback']
        entry['feedback'] = proof
        if sum(proof['micro_m'])<proof['nominal_m']:
            break
        def acknowledged(step,now):
            return Instant(now.epoch+1,now.tick+2,now.stamp+.1,1,True,True,2)
        controller.execute(answer,view,acknowledged)
    return rows


def predict():
    spec = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',spec)
    raw = {}
    for group in GROUPS:
        p = DATA/group/'recovery'
        check(read(HOME/group/'recovery/lock.json')==lock(p),'changed optical input')
        events = read(p/'predictions.json')
        check(list(events)==list(SLOTS),'lost trajectory')
        for slot,items in events.items():
            raw[group+'/'+slot] = choose(items)
    check(spec==plan(),'different sources')
    emit(OUT/'predictions.json',raw)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(raw):
    check(list(raw)==KEYS,'wrong cohort')
    rows = {}
    for key,events in raw.items():
        group,slot = key.split('/')
        files = read(HOME/group/'lock.json')
        rec = read(HOME/group/'recovery/scores.json')[slot]['recovery']
        p = DATA/key
        check(all(sha(p/file)==files[slot+'/'+file] for file in ('run.json','support.npz')),'changed trace')
        d = read(p/'run.json')
        with np.load(p/'support.npz',allow_pickle=False) as z:
            nodes = z['nodes']
        shots = rec['shots']
        check(list(events)==['recovery_'+str(i) for i in range(len(events))]
              and len(events)<=len(shots),'missing exposure')
        row = rows[key] = dict(history=sha256(nodes.tobytes()).hexdigest(),reads=len(events),pulls=[])
        stopped = False
        for i,(tag,sample) in enumerate(events.items()):
            s = shots[i]
            item = d[tag]
            check(not stopped and item['event']['ids']==sample['ids'] and s['tick']==item['before']['tick']
                  and s['measured']['action']==sample['action'] and s['measured']['e_out_mm']==sample['value'],
                  'stale or altered observation')
            if 'feedback' not in sample:
                check(not s.get('decision',{}).get('requested_m') and sample.get('veto',False)==(not s['consumed']),
                      'changed no-pull decision')
                continue
            t = s['tick']
            proof = sample['feedback']
            expected = [v for x in proof['micro_m'] for v in control.increments(x)]
            full = [v for x in s['decision']['micro_m'] for v in control.increments(x)]
            check(s['consumed'] and s['decision']['requested_m']==proof['nominal_m']
                  and expected==full[:len(expected)] and 0<len(expected)<=len(full),'unmatched actuator prefix')
            end = t+2*len(full)
            check(shots[i+1]['tick']==end+1,'lost next actual observation')
            records = [v for v in rec['increments'] if t<=v['start']<end]
            check(len(records)==2*len(full) and all(
                r['start']==t+2*(j//2) and r['end']==r['start']+2 and r['readback'] and r['accepted']
                and r['kind']==('psm1','psm3')[j%2] and r['step_m']==full[j//2]
                for j,r in enumerate(records)),'unconfirmed physical step')
            tick = t+2*len(expected)
            stopped = tick!=end
            row['pulls'].append(dict(start=t,readback=tick,original=end,changed=stopped,
                agrees=s['physical']['span']['agrees'],decision=proof,
                prefix=reference.spans(nodes[143],nodes[tick-1]),
                full=reference.spans(nodes[143],nodes[end-1])))
        check(stopped or len(events)==len(shots),'lost observations')
    return rows


def summarize(rows):
    check(list(rows)==KEYS,'lost cohort')
    pulls = [p for r in rows.values() for p in r['pulls']]
    changed = [p for p in pulls if p['changed']]
    check(all(0.<sum(p['decision']['micro_m'])<=p['decision']['nominal_m'] and
              p['changed']==(p['readback']<p['original']) for p in pulls),'invalid prefix')
    return dict(attempts=len(rows),reads=sum(v['reads'] for v in rows.values()),updates=len(pulls),
        shorter=len(changed),distinct_changed=len({r['history'] for r in rows.values()
                                                   if any(p['changed'] for p in r['pulls'])}),
        neutral=sum(p['prefix']['neutral'] for p in changed),
        eligible=bool(changed and all(p['prefix']['neutral'] for p in changed)
                      and all(p['agrees'] for p in pulls)),authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed optical comparison')
    rows = grade(read(OUT/'predictions.json'))
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction receipt')
        score(sys.argv[2])
