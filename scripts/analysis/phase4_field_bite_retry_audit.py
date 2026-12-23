"""Check the physical third stroke separately from camera and support reconstruction."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_field_bite as transfer
import phase4_field_stage_audit as prior
import phase4_field_bite_history as history
from phase4_field_bite_history import (SLOTS,ARMS,old,chain,parked,audit,base,check,sha,read,replay,AT,
                                       predict,second_review,trace,pairing)
from phase4_field_bite import NAMES,STEPS,HOME
from phase4_field_temporal import lock


def stroke(d,r,nodes,tcp,limits):
    cycle = d.get('camera_stroke')
    count = len(r['moves'])
    if not cycle:
        check(count<=15 and d['closures']==2 and all(k not in d for k in NAMES),'unrecorded opening')
        return None
    placed = d['placement']
    before = placed['action']['after']
    commands = cycle['actions']
    proof,cap = cycle['proof'],cycle['reserve']
    trace = cycle['trace']
    far = d['recheck']['rows']['field_3']
    at = parked.instant(d['field_3'])
    check(placed['complete'] and placed['steps']==d['approach']['steps']==388
          and not placed['open_authority'] and len(d['approach']['trace'])==32
          and 'restore' not in d['approach'] and placed['staged']['proof']==proof
          and placed['staged']['reason'] is None and cap['token']==d['third']['verdict']['token']
          and cap['prefix']==5 and cap['closures']==2 and proof['stamp']==cap['stamp']==r['monitor'][387]['time_s']
          and cap['start_q']==proof['q'] and cap['end_q']==proof['end_q']
          and cap['digests']==[d[k+'_native']['digest'] for k in transfer.STAGE]
          and 0.<cap['forward_mm']<=cap['cap_mm'] and cap['room_mm']>0.
          and cycle['approach']==d['approach']['choice']['selected']
          and np.allclose(tcp[352:],tcp[352],atol=1.e-7,rtol=0.) and 0<len(commands)<=6
          and len(trace)==len(nodes)-388 and count==15+sum(i in (3,5,6,7) for i in range(2,2+len(commands))),
          'unverified third handoff')
    keys = list(cycle['images'])
    closed = len(commands)>=3
    check(keys==list(cycle['hold'])==list(NAMES[:len(keys)]) and d['closures']==2+int(closed)
          and len(cycle['positions'])==len(keys)*int('obstacle' in d['field']),'missing stroke record')
    cursor = 15
    targets = []
    for i,a in enumerate(commands,2):
        dt,j,duration,verb = transfer.chain.ACTIONS[i]
        start = transfer.BASE+dt
        end = start+duration
        after = a['after']
        open_jaw = i in (2,3)
        value = transfer.chain.motion(cycle,i)
        check(a['before']==before and a['position']==15+i and a['serial']==20+j
              and a['start']==r['monitor'][start-1]['time_s'] and a['steps']==end
              and a['end']==r['monitor'][end-1]['time_s'] and a['value']==value
              and all(after[x]==before[x] for x in ARMS)
              and np.allclose(after['psm2']['joints'],.5 if open_jaw else 0.,rtol=0.,atol=1.e-6)
              and all(d[k]['consumed'] for k in NAMES[:j-4]),'unbound stroke command')
        if verb is None:
            check(a['name']=='setToolPose' and r['moves'][cursor]==dict(q=value,closed=not open_jaw,accepted=True)
                  and np.allclose(after['psm2']['q'],value,atol=1.e-6,rtol=0.),'unconfirmed travel')
            cursor += 1
        else:
            check(a['name']=='setGrip' and before['psm2']['q']==after['psm2']['q'],'moved during closure')
        for step in range(start+1,end+1):
            sample = trace[step-389]
            q = np.asarray(sample['q'])
            check(sample['position']==16+i and sample['serial']==20+j
                  and sample['ecm']==list(at.ecm) and transfer.stage.path.geo.in_limits(q,limits,3.)
                  and (verb is None or sample['q']==before['psm2']['q'])
                  and (step!=end or sample['q']==after['psm2']['q'] and sample['jaws']==after['psm2']['joints']),
                  'inconsistent actuator readback')
        cp = r['checkpoints']['visual_step_3_'+str(i)]
        check(cp['closures']==2+int(i>=4) and cp['t']==a['end']
              and cp['edges']==r['checkpoints']['visual_step_3_4' if i>=4 else 'visual_approach_end']['edges'],
              'unexpected cut or later damage')
        targets.append(dict(position=a['position'],serial=a['serial'],start=start,end=end,name=a['name'],
                            value=value,q=after['psm2']['q'],jaws=after['psm2']['joints']))
        before = after
    check(cursor==count,'unaccounted move')
    for t,sample in enumerate(trace,389):
        check(sample['step']==t and sample['stamp']==r['monitor'][t-1]['time_s']
              and abs(sample['stamp']-far['stamp']-.05*(t-356))<1.e-7
              and sample['serial']==24+sum(step<t for step in STEPS)
              and (t<=459 or sample['position']==23 and sample['q']==before['psm2']['q']
                   and sample['jaws']==[0.,0.] and sample['ecm']==list(HOME if t==461 else at.ecm)),
              'missing or late sample')
    images = []
    for i,k in enumerate(keys):
        shot = d[k]
        step = STEPS[i]
        sample = trace[step-389]
        check(sample['q']==shot['q'] and sample['jaws']==shot['jaws'] and sample['step']==shot['steps']==step
              and sample['stamp']==shot['stamp'] and shot['shutter']['serial']==25+i
              and shot['digest']==cycle['images'][k]['result']['digest'] and
              shot['consumed']==('decision' in shot)==('reason' not in shot)
              and (i>=2 or shot['consumed'] or len(nodes)==step and not closed),
              'mismatched physical exposure')
        item = dict(step=step,serial=25+i,stamp=shot['stamp'],name=k,work=shot['work_digest'],digest=shot['digest'],
                    accepted=shot['consumed'],reason=shot.get('reason'))
        if cycle['positions']:
            point = cycle['positions'][i]
            obstacle = d['field']['obstacle']
            serial = 8+i
            offset = .0004*(3-abs((serial+3)%12-6)) if obstacle['mode']=='moving' else 0.
            world = np.asarray(obstacle['origin'])+offset*np.asarray(obstacle['axis'])
            check(point['stamp']==sample['stamp'] and point['serial']==serial and abs(point['offset_m']-offset)<1.e-10
                  and np.allclose(point['position'],world,atol=1.e-7,rtol=0.),'incorrect obstacle pose')
            item.update(offset_mm=1000.*offset)
        images.append(item)
    returned = cycle.get('restore')
    if cycle['complete']:
        check(len(commands)==6 and len(keys)==4 and cycle['steps']==len(nodes)==460+int(at.ecm!=HOME)
              and np.allclose(before['psm2']['q'],cycle['approach']['start_q'],atol=1.e-6,rtol=0.)
              and cycle['confirmed']==all(x['accepted'] for x in images)
              and bool(returned)==(at.ecm!=HOME) and d['closed'],'incomplete retraction')
        if returned:
            check(returned==dict(start=r['monitor'][459]['time_s'],end=r['monitor'][460]['time_s'],
                                 target=list(HOME),from_ecm=list(at.ecm)),'wrong camera return')
    else:
        check(not r['passed'] and not returned and len(nodes)==commands[-1]['steps'],'unbound stop')
    return dict(reserve=cap,commands=targets,frames=images,closed=closed,complete=cycle['complete'],
                confirmed=cycle.get('confirmed',False),restore=returned,tracked=len(trace))


def summarize(rows,batch):
    check(list(rows)==list(SLOTS),'changed population')
    totals = dict(steps=0,paired=0,safe=0,attempts=0,closures=0,third=0,exact_third=0,post_pair=0,
                  retracted=0,off_axis=0,verified=0,matched_files=0)
    outcomes = {}
    for n,r in rows.items():
        stats,damage,cycle = r['support'],r['damage'],r['stroke']
        pair = r['paired']
        check(pair['matched']==(pair['states'] and pair['commands'] and 0<pair['images']==pair['identical'])
              and len(damage['events'])==r['closures'] in (2,3)
              and r['scenario']==batch['binding']['field_protocol']['scenarios'][SLOTS.index(n)]
              and len(r['visits'])==3 and all(v['matched'] for v in r['visits'].values())
              and all(v['accurate'] and v['functional'] for v in r['entry'].values()) and len(r['entry'])==8
              and len(r['hold'])==18 and all(v['verified'] for v in r['hold'].values()),'unbound prefix')
        totals['paired'] += pair['matched']
        totals['matched_files'] += pair['identical']
        totals['steps'] += stats['steps']
        totals['safe'] += stats['safe']
        totals['closures'] += r['closures']
        totals['off_axis'] += len(damage['off_centre'])
        if stats['safe']:
            check(stats['tracked']==stats['steps'] and stats['max_drift_mm']<=.5 and not stats['torn']
                  and all(stats[a]['retained']>=3 and stats[a]['deepest_mm']>=2.5
                          and stats[a]['min_deep_nodes']>=2 for a in ARMS),'unearned support')
        if cycle:
            totals['attempts'] += 1
            moves = cycle['commands']
            frames = cycle['frames']
            k = len(frames)
            count = len(moves)
            check(0<count<=6 and [x['position'] for x in moves]==list(range(17,17+count))
                  and [x['serial'] for x in moves]==[24,25,26,26,26,26][:count]
                  and [x['start'] for x in moves]==[388,391,406,414,429,444][:count]
                  and [x['end'] for x in moves]==[391,406,414,429,444,459][:count]
                  and [x['name'] for x in moves]==['setGrip','setToolPose','setGrip',*['setToolPose']*3][:count]
                  and [x['serial'] for x in frames]==list(range(25,25+k))
                  and [x['name'] for x in frames]==list(NAMES[:k])
                  and [x['step'] for x in frames]==list(STEPS[:k]) and k<=4
                  and len({f[col] for f in frames for col in ('work','digest')})==2*k
                  and all(x['accepted']==(x['reason'] is None) for x in frames)
                  and cycle['tracked']==stats['steps']-388 and pair['tick']==388
                  and cycle['closed']==(count>=3)==(r['closures']==3)
                  and (count<2 or k>=1 and frames[0]['accepted'])
                  and (count<3 or k>=2 and frames[1]['accepted'])
                  and cycle['confirmed']==(k==4 and all(x['accepted'] for x in frames))
                  and (not cycle['complete'] or k==4 and count==6 and stats['steps']==460+int(bool(cycle['restore']))),
                  'unverified command or observation sequence')
            cap = cycle['reserve']
            check(cap['prefix']==5 and cap['token']==[2,21] and cap['closures']==2 and cap['room_mm']>0.
                  and 0.<cap['forward_mm']<=cap['cap_mm'] and moves[0]['value']==.5
                  and (count<2 or moves[1]['value']==cap['end_q']) and (count<3 or moves[2]['value']==0.)
                  and (count<4 or moves[3]['value']==cap['start_q']),'unbound reservation')
            totals['retracted'] += cycle['complete']
            totals['post_pair'] += cycle['confirmed']
        else:
            check(r['closures']==2 and stats['steps']==pair['tick']<=357,'unexplained late motion')
        third = r['closures']==3
        totals['third'] += third
        exact = damage['exact'] and damage['lost']==(14 if third else 10) and not damage['off_centre']
        if exact:
            check(damage['prefix']==damage['partial']==damage['farthest']==(7 if third else 5)
                  and all(e['exact'] for e in damage['events']),'wrong exact count')
        totals['exact_third'] += bool(third and exact)
        ok = bool(third and exact and stats['safe'] and pair['matched'] and cycle['complete']
                  and cycle['confirmed'] and r['outcome']=='completed' and all(e['passed'] for e in damage['events']))
        totals['verified'] += ok
        outcomes[n] = dict(scenario=r['scenario'],steps=stats['steps'],closures=r['closures'],
            lost=damage['lost'],off_axis=len(damage['off_centre']),exact_third=bool(exact and third),
            verified=ok,first_refusal=next((x['reason'] for x in cycle['frames'] if x['reason']),None)
            if cycle else r['approach_reason'])
    return dict(totals,results=outcomes,independent_trials=0,complete_cuts=0,active_recovery=0,authority=False,
                qualification=False)


def score(exp,pin):
    import phase4_field_bite_replay as optical
    def verify():
        parent = exp.previous.OUT/'field'
        frozen = read(parent/'summary.json')
        spec = read(exp.SPEC)
        start = read(optical.OUT/'start.json')
        check(start==optical.plan(pin) and read(optical.OUT/'lock.json')==lock(optical.OUT)
              and not (exp.OUT/'field/scores.json').exists() and sha(parent/'summary.json')==spec['previous']
              and sha(parent/'scores.json')==frozen['scores'] and sha(exp.previous.OUT/'lock.json')==frozen['physical']
              and all(sha(exp.ROOT/k)==v for k,v in read(exp.OUT/'registration.json')['acquisition_sources'].items()),
              'changed assessment or unsealed optics')
        return sha(optical.OUT/'lock.json')
    new_lock = verify()
    batch,first,second,pairs,repeat = replay.verify(exp,pin)
    files = read(exp.OUT/'lock.json')
    cases = base.session.conditions(batch)
    runtime = old.stage.native.LuaRuntime()
    model,limits,_ = exp.first.reach.constants()
    rows = {}
    for n in SLOTS:
        folder = exp.OUT/n
        d,r = read(folder/'run.json'),read(folder/'result.json')
        stats,nodes,tcp,axes = trace(folder,d,r,batch)
        paired = pairing(exp,n,d,r,nodes,tcp,axes)
        initial = history.prefix(exp,folder,batch,d,r,nodes,axes,first[n],second[n],pairs[n],runtime)
        if r['passed']:
            exp.at(exp.sensor.validate_camera(d['station_audit']),batch['station'])
        act = stroke(d,r,nodes,tcp,limits)
        if act:
            # Verify the parked observation solely up to step 356. It precedes any new stroke.
            with patch.object(parked,'moves',prior.moves):
                field = parked.field(d,dict(r,passed=d['field']['complete']),repeat[n],files,folder,model,
                                     cases[n],nodes[:356],tcp[:356])
            check(field['confirmed'] and field['complete'],'unconfirmed camera placement')
            goal = np.asarray(d['approach']['choice']['selected']['goal_q'])
            prior.verify_adjustment(d,r,model,goal,parked.instant(d['field_3']))
            for i,k in enumerate(transfer.stage.SHOTS):
                row = (d['approach'] if i<2 else d['placement'])['rows'][k]
                prior.work(d,files,folder,k,i,r['monitor'][row['steps']-1]['time_s'],row)
        else:
            field = prior.field(d,r,repeat[n],files,folder,model,cases[n],nodes,tcp)
        with patch.object(chain,'AT',AT):
            damage = chain.damage(exp,folder,d,r,nodes,axes)
        rows[n] = dict(initial,outcome=r['outcome'],error=r.get('error'),scenario=cases[n].scenario,
            support=stats,closures=d['closures'],paired=paired,damage=damage,stroke=act,field=field,approach_reason=d['approach']['choice']['reason'])
    report = summarize(rows,batch)
    check(verify()==new_lock,'changed optical predictions')
    out = exp.OUT/'field'
    exp.emit(out/'scores.json',rows)
    exp.emit(out/'summary.json',dict(report,lock=pin,physical=sha(exp.OUT/'lock.json'),scores=sha(out/'scores.json'),
                                    optical=new_lock,scorer=sha(Path(__file__)),parent=sha(Path(chain.__file__))))
    print('seal',sha(out/'summary.json'),flush=True)
