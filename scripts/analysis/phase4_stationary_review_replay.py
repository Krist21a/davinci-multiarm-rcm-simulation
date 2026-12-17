"""Compare unchanged paired optical judgments at the same stamped simulation states."""
from copy import deepcopy
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import run_phase4_second_bite as first
import run_phase4_second_bite_v2 as tracking
import phase4_stationary_review as policy
from phase4_second_replay import lock
from run_phase4_second_bite_v2 import HOME,DATA,ROOT,read,emit,sha,check,SLOTS

ID = 'phase4_stationary_review_v1'
OUT = DATA/ID
GROUPS = {first:'aefe6678667bb763121e70318911f2b7c391a61588a327d0e1d9a8d6ed158900',tracking:'931ab3b5eff5623cb3d2ece484391a6a4ee0f7104b36aa3cd955081c6a827829'}
NAMES = [e.ID+'/'+k for e in GROUPS for k in SLOTS]
FAULTS = ('timestamp','motion','station','duplicate','retry','timing','invalid','shutter')


def registration():
    for exp,pin in GROUPS.items():
        b = HOME/exp.ID
        r = b/'continuation'
        report = read(r/'summary.json')
        check(sha(r/'summary.json')==pin and report['physical']==sha(b/'lock.json')
              and report['scores']==sha(r/'scores.json') and report['lock']==sha(r/'lock.json'),
              'different source series')
    files = [Path(m.__file__) for m in (policy,policy.bind,policy.review,policy.gate,policy.clock,first,tracking)]
    files += [Path(__file__),ROOT/'scripts/task/phase4_review_veto.py']
    return dict(id=ID,parents={e.ID:k for e,k in GROUPS.items()},slots=NAMES,negatives=list(FAULTS),
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                design='Development replay only. Include all intact visits and every observed review after '
                       'the first closure. Keep raw timing, original outcomes and unchanged worker response '
                       'checks. Separate paired image acquisition, summed processing and ECM round-trip from '
                       'optical acceptance at a frozen instant. Require an unchanged sensor, both shutters, '
                       'unchanged arms, matching station receipts, the original paired optical veto, and for '
                       'a review after cutting the original accepted advance. Require eight injected faults '
                       'to stop each visit. Never continue a refused history, grant motion or revise a score.')


def challenge(pair,gate,completed):
    stopped = []
    for fault in FAULTS:
        item = deepcopy(pair)
        if fault=='timestamp':
            item['guards'][2]['sample']['stamp'] += .05
        elif fault=='motion':
            item['guards'][2]['arms']['psm2']['q'][0] += .01
        elif fault=='station':
            item['guards'][2]['sample']['digest'] = '0'*64
        elif fault=='duplicate':
            item['narrow_hash'] = item['wide_hash']
        elif fault=='retry':
            item['wide']['attempt_at_pause'] = 2
        elif fault=='timing':
            item['processing_ms'] -= 1.
        elif fault=='invalid':
            item['processing_ms'] = float('nan')
        elif fault=='shutter':
            item['frames']['narrow']['shutter']['serial'] -= 1
        trial = deepcopy(gate)
        try:
            policy.reconcile(trial,item,item['work'],completed)
        except policy.fsm.Stop:
            check(trial.phase=='stopped','reusable veto after refusal')
            stopped.append(fault)
    return stopped


def assess(pair,gate,completed):
    before = deepcopy(pair)
    denied = challenge(pair,gate,completed)
    result = policy.reconcile(gate,pair,pair['work'],completed)
    check(pair==before,'changed optical history')
    timings = policy.clocks(pair)
    return dict(status=result.status,prefix=result.prefix,negatives=denied,original=pair['accepted'],
                original_reason=pair.get('refusal'),processing=timings['processing'],
                acquisition=timings['acquisition'],visit=policy.clock.assess(True,pair['elapsed_ms']))


def predict():
    plan = registration()
    models,selection = policy.host.parameters()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    rows = {}
    with policy.development(),patch.object(first.gate,'valid',first.live.live.functional):
        for exp in GROUPS:
            files = read(HOME/exp.ID/'lock.json')
            source = read(HOME/exp.ID/'registration.json')
            model,limits,_ = exp.first.reach.constants()
            for name in SLOTS:
                f = exp.OUT/name/'run.json'
                check(sha(f)==files[name+'/run.json'],'changed observations')
                log = read(f)
                gate = policy.host.Veto(models,selection)
                pair = log['pair']
                check(policy.bind.credential({k:log['observations'][k] for k in ('reference','stage','arrival')})
                      ==pair['work'],'wrong reference')
                # Before reference commitment only the first four station guards exist.
                pending = dict(pair,accepted=False,committed=False,guards=pair['guards'][:4])
                interlock = policy.gate.Interlock()
                interlock.witness(policy.host.Veto(models,selection),pending)
                check(interlock.accepted[1]==policy.gate.reference(pair),'changed opening evidence')
                r = rows[exp.ID+'/'+name] = [assess(pair,gate,0)]
                if 'second' in log:
                    check(pair['accepted'] and pair['committed'],'missing original commit')
                    answer = exp.inspect(log['open'],log['observations']['settled'],log['opening']['ticket'],
                                         source['station'],model,limits,gate)
                    check(answer==log['open']['decision'] and gate.phase=='review'
                          and policy.review.witness(log)==log['second']['work'],'different first advance')
                    r.append(assess(log['second'],gate,1))
    check(registration()==plan,'changed sources')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print(sha(OUT/'lock.json'),flush=True)


def summarize(rows):
    check(list(rows)==NAMES,'changed histories')
    events = []
    for exp in GROUPS:
        records = read(HOME/exp.ID/'continuation/scores.json')
        for name,r in records.items():
            output = rows[exp.ID+'/'+name]
            visits = [r['binding']]+([r['second']] if r['second'] else [])
            for index,(event,original) in enumerate(zip(output,visits,strict=True)):
                check(original['matched'] and original['wide']==event['status']==('BELOW_CERT' if index else 'UNCUT')
                      and event['prefix']==(3 if index else 0) and event['negatives']==list(FAULTS)
                      and event['original']==original['accepted'] and event['original_reason']==original['refusal']
                      and event['processing']==policy.clock.assess(True,original['processing_ms'])
                      and event['acquisition']==[policy.clock.assess(True,t) for t in original['acquisition_ms']]
                      and event['visit']==policy.clock.assess(True,original['elapsed_ms']),'unverified visit')
                if not event['original']:
                    check(event['original_reason']=='missing or late review' and not event['processing']['strict'],
                          'not an aggregate deadline refusal')
                events.append(event)
    return dict(histories=len(rows),visits=len(events),functional=len(events),
                negatives=sum(len(v['negatives']) for v in events),original=sum(v['original'] for v in events),
                processing_200_ms=sum(v['processing']['strict'] for v in events),
                round_trip_200_ms=sum(v['visit']['strict'] for v in events),
                commands=0,qualification=False,authority=False)


def score(pin):
    check(read(OUT/'start.json')==registration() and sha(OUT/'lock.json')==pin
          and read(OUT/'lock.json')==lock(OUT),'unlocked stationary comparisons')
    rows = read(OUT/'predictions.json')
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected sealed predictions')
        score(sys.argv[2])
