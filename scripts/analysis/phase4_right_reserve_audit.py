"""Verify a paired reserve from independent image replay, actuator receipts and actual tool frames."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_right_lead_audit as paired
from phase4_right_lead_audit import ARMS,position
import phase4_right_lead_pairing as clocks
import phase4_open_registered_audit as base
from phase4_open_registered_audit import (sync,dual,check,sha,read,ROOT,HOME,SLOTS,evidence,
                                           TICKS,TAGS,START,END,study,reader)


def plan(exp,pin):
    result = base.plan(exp,pin)
    for path in (Path(__file__),Path(base.__file__),Path(paired.__file__),Path(clocks.__file__),Path(clocks.clock.__file__)):
        result['inputs'][path.relative_to(ROOT).as_posix()] = sha(path)
    return result


def movement(rec,tcp,u):
    """Rebuild the matched fixture, eight equal returns and optional three reserved waypoints."""
    events,commands = rec['events'],rec['increments']
    initial = tcp[352]
    check(np.array_equal(rec['initial'],initial) and np.array_equal(rec['axis'],u)
          and len(events) in (26,32) and rec['steps']==len(tcp) and not rec['failed'],
          'wrong support history')
    reserved = len(events)==32
    check(('reserve' in rec)==reserved,'missing or unsolicited reserve')
    at,index,travel = 353,0,np.zeros(2)
    def proof(rows):
        physical = position(initial,u,travel,tcp[at-1])
        check(len(rows)==2 and all(x['kind']==a and x['closures']==2 and x['end']==at
              and x['accepted'] is x['closed'] is x['readback'] is True
              and abs(x['net_mm']-physical['displacement_mm'][j])<1.e-8
              and abs(x['residual_mm']-physical['distance_mm'][j])<1.e-8
              for j,(a,x) in enumerate(zip(ARMS,rows,strict=True))),'wrong bilateral readback')
    for i in range(len(events)//2):
        pair = events[2*i:2*i+2]
        if i in (5,9,13):
            check(np.array_equal(tcp[at-1],tcp[at]),'movement during exposure')
            at += 1
        step = -.0003 if i<5 else .00015 if i<13 else .0001
        n = 6 if i<5 else 3
        applied = np.array([step,step if i<13 else .0002/3])
        check(all(x['first']==index and x['start']==at and abs(x['step_m']-step)<1.e-15
              and ('applied_m' in x)==(i>=13) and abs(x.get('applied_m',step)-applied[j])<1.e-15
              for j,x in enumerate(pair)),'changed recovery waypoint')
        for _ in range(n):
            rows = commands[index:index+2]
            check(len(rows)==2 and all(x['start']==at and abs(x['step_m']-applied[j]/n)<1.e-15
                  and abs(x['step_m'])<=.00005 and np.shape(x['q'])==(6,) and np.isfinite(x['q']).all()
                  for j,x in enumerate(rows)),'incorrect actuator allocation')
            travel += applied/n
            at += 2
            index += 2
            check(at<=len(tcp),'missing physical steps')
            position(initial,u,travel,tcp[at-2])
            proof(rows)
        check(all(x['last']==index for x in pair),'missing pair receipt')
        proof(pair)
    check(index==len(commands)==2*rec['epoch'] and np.array_equal(tcp[at-1:],
          np.broadcast_to(tcp[at-1],tcp[at-1:].shape)),'unexplained motion')
    if reserved:
        r = rec['reserve']
        check(r['completed']==3 and r['start']==464 and r['source']=='recovery_2'
              and abs(r['authorized_m']-.0003)<1.e-15 and len(r['applied_m'])==2
              and np.allclose(r['applied_m'],[.0003,.0002],rtol=0.,atol=1.e-15),'incorrect reserve receipt')
    actual = position(initial,u,travel,tcp[-1])
    return dict(verified_pairs=len(events)//2,physical_pairs=index//2,reserved=reserved,
                applied_mm=((travel+.0015)*1000.).tolist(),net_mm=(travel*1000.).tolist(),
                actual_mm=actual['displacement_mm'].tolist())


def prefix(exp,name,d):
    """Exclude only elapsed times after checking both clocks and their functional decisions."""
    result = paired.prefix(exp,name,d)
    old = exp.control
    original = read(evidence(old.OUT/name,read(old.OUT/'lock.json'),'run.json'))
    prior = read(HOME/old.ID/'recovery/scores.json')[name]
    a,b = clocks.functional(original),clocks.functional(d)
    flags = dict(result['flags'],wide=a[0]==b[0])
    return dict(result,flags=flags,matched=all(flags.values()),control_times=a[1],observed_times=b[1],
                old_steps=prior['support']['steps'],old_lost=prior['damage']['lost'])


def grade(exp,name,pred,b):
    result = sync.grade(exp,name,pred,b)
    files = read(exp.OUT/'lock.json')
    folder = exp.OUT/name
    d = read(evidence(folder,files,'run.json'))
    result['motion'] = b['recovery']['movement']
    third = result['rows'][2]
    receipt = d['recovery'].get('reserve')
    check(third['tag']=='recovery_2' and third['tick']==464 and
          (receipt is not None)==result['motion']['reserved']==bool(third['events']),
          'reserve without a request')
    if receipt:
        check(third['accepted'] and third['events']==6 and third['transition']=='RECOVER_TENSION'
              and [receipt['hd'],receipt['wide']]==third['images']
              and abs(third['requested_mm']-.3)<1.e-12,'unbound authorization')
    else:
        check(result['steps']==464 and not result['restarted'],'action after refused pull')
    checks = result['opening'] = {}
    events = b['damage']['events']
    result['third_cut'] = events[2] if len(events)>=3 else None
    if START not in pred:
        check(not result['third_cut'] and result['closures']<=2,'closed without opening')
        return result
    with np.load(evidence(folder,files,'support.npz'),allow_pickle=False) as f:
        nodes,tcp = f['nodes'],f['tcp']
    actions = d['cycles']['2']['actions']
    by_key = {v['tag']:v for v in result['rows']}
    for j,k in enumerate((START,END)):
        if k not in pred:
            continue
        at = d[k]['steps']
        row = by_key[k]
        item = pred[k]
        fresh = item.get('open')
        check(row['tick']==at==TICKS[4+j] and row['consumed']==bool(fresh)
              and (fresh or len(nodes)==at and not result['verified']),'continued without geometry')
        if not fresh:
            continue
        clock = d['open_evidence'][k]['clock']
        fixed = np.array_equal(tcp[483:at],np.broadcast_to(tcp[483],tcp[483:at].shape))
        allowed = fresh['accepted']
        physical = b['hold'][k]
        check(fresh['images'][-2:]==row['images'] and not fresh['authority']
              and allowed==clock['functional']
              and (allowed or len(nodes)==at and not result['verified']) and len(actions)>=3+j
              and (len(actions)==3+j or allowed and actions[3+j]['start']==d[k]['stamp'])
              and d[k]['decision']['encoder_mm']<=.40,'changed primary evidence')
        good = all(x['action']=='in_band' for x in row['loaded'].values())
        verified = bool(allowed and fixed and good and physical['verified'] and row['correct']
                        and row['label']=='quiet' and row['sync'][0]['bracket'])
        checks[k] = dict(tick=at,images=row['images'],accepted=allowed,clock=clock,
                         encoder_mm=d[k]['decision']['encoder_mm'],fixed=fixed,normal=good,
                         verified=verified,physical=physical['physical'])
        if k==END and 'registration' in item:
            receipt = item['registration']
            proposal = receipt['proposal']
            old = dict(receipt['shadow'],timing=dict(functional=False))
            check(reader.eye.fault(old) and proposal['usable'] and proposal['displaced']
                  and reader.eye.contour.verdict(proposal['registration'])==proposal['registration']['checks']
                  and proposal['registration']['checks']['registered'],'different recovered geometry')
            history = {h:d[h]['steps'] for h in TAGS[:-1]}
            grades = study.previous.original.assess(proposal['registration'],nodes,at,history)
            correct = study.previous.original.verified(grades,'registered')
            checks[k].update(verified=bool(verified and correct),displaced=proposal['displaced'],
                             measured=proposal['current']['measurement'],alarm=proposal['alarm'],
                             registered=correct,grades=grades)
    return result


def summarize(rows):
    report = sync.base.summarize(rows)
    exact = pairs = verified = registered = 0
    improved = regressed = 0
    timings = []
    for result in rows.values():
        prefix = result['prefix']
        group = result['opening']
        check(list(group)==[START,END][:len(group)] and
              prefix['steps']==464 and prefix['old_steps']>=464 and prefix['matched']
              and result['motion']['reserved']==(result['steps']>464),'wrong comparison')
        improved += int(result['closures']>prefix['old_closures'])
        regressed += int(result['closures']<prefix['old_closures'])
        seen = set()
        for row in result['rows']:
            if row['tag'] not in TAGS:
                continue
            seq = row['sync']
            images = [q for x in seq for q in x['images']]
            check(row['tick']==TICKS[TAGS.index(row['tag'])] and len(seq)==3
                  and seq[0]['images']==row['images'] and len(set(images))==6 and not seen.intersection(images)
                  and all(v['negatives']==4 and (not v['bracket'] or v['center']) for v in seq),
                  'changed passive exposures')
            pairs += 3
            seen.update(images)
        for i,(k,x) in enumerate(group.items()):
            check(x['tick']==TICKS[4+i] and x['accepted']==x['clock']['functional']
                  and (x['accepted'] or result['steps']==x['tick'])
                  and (not x['verified'] or x['accepted'] and x['fixed'] and x['normal']
                       and x['physical']['agrees'] and x['encoder_mm']<=.40),'wrong open checks')
            timings.append(x['clock']['ms'])
        both = len(group)==2 and all(x['accepted'] for x in group.values())
        ok = both and all(x['verified'] for x in group.values())
        changed = both and 'registered' in group[END]
        cut = result['third_cut']
        check((not result['verified'] or ok) and (result['closures']<3 or both)
              and (not cut or result['closures']>=3) and (not changed or group[END]['displaced']
              and group[END]['alarm']['action']=='would_pull' and group[END]['measured']['action']=='in_band'),
              'unsupported third closure')
        registered += int(changed)
        verified += int(ok)
        exact += int(bool(ok and cut and cut['target']==7 and cut['passed'] and cut['exact'] and
                          cut['aligned'] and cut['edges']['newly_dead_edges']==14))
    return dict(report,paired_images=sum(r['prefix']['images'] for r in rows.values()),
                paired_steps=sum(r['prefix']['steps'] for r in rows.values()),synchronized=pairs,
                extra_steps=sum(r['prefix']['additional_steps'] for r in rows.values()),
                open_ms=timings,open_within_200_ms=sum(t<=200 for t in timings),
                registered=registered,opening_verified=verified,exact_third=exact,
                reserved=sum(r['motion']['reserved'] for r in rows.values()),
                prior_steps=sum(r['prefix']['old_steps'] for r in rows.values()),
                prior_third=sum(r['prefix']['old_closures']>=3 for r in rows.values()),
                improved_closures=improved,regressed_closures=regressed,
                prior_resumed=sum(r['prefix']['old_restart'] for r in rows.values()),
                paired_progress=not regressed and improved>0 and exact==report['third']
                    and report['paired_confirmations']==report['restarted'] and not report['off_axis'])


def predict(exp,pin):
    with patch.multiple(dual,plan=plan,schedule=base.schedule,observe=base.observe):
        dual.predict(exp,pin)


def score(exp,pin):
    with patch.multiple(dual,plan=plan,prefix=prefix),patch.object(exp.independent,'movement',movement):
        dual.score(exp,pin)


def compare(exp,pin):
    with patch.multiple(dual,plan=plan,schedule=base.schedule,grade=grade,summarize=summarize):
        dual.compare(exp,pin)
