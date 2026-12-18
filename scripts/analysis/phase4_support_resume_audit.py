"""Sealed re-rendered optical decisions followed by exact-step physical and command audit."""
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_support_resume as bridge
from phase4_support_resume import base,clock,visual
from phase4_relax_interpolated_audit import (fixture,optical,physical,movement,smooth,ARMS,old,
                                             replay,live,read,check,emit,sha,SLOTS)
import phase4_resume_timing_audit as timing
from phase4_resume_timing_audit import (session,chain,control,mechanical,previous,entry)
import phase4_resume_audit as resume
import phase4_placement_audit as placement
import phase4_transverse_audit as independent


def one(folder,files,ask):
    events = independent.one(folder,files,ask)
    d = read(folder/'run.json')
    images = {}
    if d.get('recovery',{}).get('complete'):
        tags = list(events)[-2:]
        check(len(tags)==2,'missing restart frames')
        with live.eyes.channel(*bridge.first.archive.constants()) as eye:
            for tag in tags:
                pixels = replay.old.frame(folder,tag,files[folder.name+'/'+tag+'.npz'])
                for a in pixels:
                    a.flags.writeable = False
                eye.reset()
                frame = live.eyes.capture(eye,pixels)
                check(frame['result']['digest']==d[tag]['digest'] and np.array_equal(pixels[1]>0,pixels[2]),
                      'invalid fresh restart image')
                images[tag] = frame
    return dict(support=events,restart=images)


def predict(exp,pin):
    with patch.object(replay,'one',one):
        replay.predict(exp,pin)


def recovery(d,r,repeated,nodes,tcp,u,case):
    source = d.get('recovery')
    out = dict(slot=case.slot,scenario=case.scenario,injected=False,confirmed=False,
               events=[],shots=[],movement=None,updates=0,requested_mm=0.)
    if source is None:
        check(not r['passed'] and not repeated,'missing checkpoint')
        return out
    point = fixture.checkpoint(d)
    check(point==source['checkpoint'] and source['observed']==list(repeated),'unbound rehearsal')
    if 'events' not in source:
        check(not r['passed'] and not repeated,'partial checkpoint')
        return out
    records = source['events']
    out.update(events=records,increments=source['increments'],movement=movement(source,tcp,u))
    if 'fixture_end' not in source:
        check(not r['passed'] and not repeated and not source['complete'],'resumed without injection')
        return out
    index = source['fixture_end']
    out['injected'] = fixture.receipt(case,records[:index])
    check(index==len(fixture.recipe(case)) and all(row['start']==353+12*(i//2)
          for i,row in enumerate(records[:index])),'changed ramp')
    serial = d['third']['sensor']
    def state(k,epoch):
        return optical.Instant(epoch,k,r['monitor'][k-1]['time_s'],serial,True,True,2)
    start = state(353+6*index,index//2)
    check(source['initial_view']==asdict(start),'unbound recovery initial instant')
    fsm = optical.Recovery(d['hold']['arrival']['ids'][0],start)
    prev = d['third']['guards'][-1]['arms']
    for i,(key,fresh) in enumerate(repeated.items()):
        row = d[key]
        actual = row['event']
        item = actual['reply']['current']['measurement']
        before = state(fsm.last.tick+1,fsm.last.epoch)
        check(row['before']==row['after']==asdict(before) and row['stamp']==before.stamp and
              row['arms']['psm2']==prev['psm2'] and all(row['arms'][a][k]==prev[a][k]
              for a in ARMS for k in ('jaw','joints')) and row['digest'] not in [d[k]['digest'] for k in
              source['observed'][:i]] and actual['reply']==fresh['reply'] and actual['ids']==fresh['ids']
              and actual['timing']==live.clock.assess(fresh['timing']['functional'],actual['timing']['ms'])
              and row['timing']==live.clock.assess(row['consumed'],row['timing']['ms'])
              and row['timing']['ms']>=actual['timing']['ms'],'changed support image, response or timer')
        check(row['shutter']==dict(sensor=serial,stamp=before.stamp,serial=i+1,role='support',
                  entropy=[d['seed'],353,i+1]) and row['main_serial']==20 and row['steps']==before.tick
              and row['q']==prev['psm2']['q'] and row['jaws']==[0.,0.],'unbound support shutter')
        bridge.lens.validate(row['lens'],before.stamp)
        shot = dict(tick=before.tick,measured=item,physical=physical(item,nodes,before.tick-1),
                    clock=row['timing'],read_clock=actual['timing'],consumed=row['consumed'])
        out['shots'].append(shot)
        try:
            answer = fsm.consume(actual,before,before)
        except ValueError as exc:
            check(not row['consumed'] and not r['passed'] and not source['complete']
                  and i+1==len(repeated) and before.tick==len(nodes)
                  and str(exc)==r['error'],'unexplained refusal')
            shot.update(reason=str(exc))
            break
        check(row['decision']==answer and row['consumed'],'changed support request')
        shot['decision'] = answer
        if answer['transition']=='RECOVER_TENSION':
            def advance(step,instant):
                nonlocal index
                pair = records[index:index+2]
                check(len(pair)==2 and all(e['step_m']==step and e['start']==instant.tick and
                      e['readback'] for e in pair),'unexecuted support step')
                index += 2
                return state(instant.tick+2*len(smooth.increments(step)),instant.epoch+1)
            if source['failed'] and i+1==len(repeated):
                check(not r['passed'] and not source['complete'],'unacknowledged recovery')
                return out
            fsm.execute(answer,before,advance)
    check(index==len(records) and source['complete']==fsm.done and not source['failed'],'incomplete recovery log')
    out.update(updates=fsm.updates,requested_mm=fsm.travel*1000.)
    if fsm.done:
        check(source['travel_m']==fsm.travel and source['requests']==fsm.updates
              and fsm.last.tick==len(nodes) and fsm.last.epoch*2==len(source['events'])
              and r['checkpoints']['visual_recovered']['edges']==r['checkpoints']['visual_follow_2']['edges'],
              'wrong completion evidence')
        last = out['shots'][-2:]
        out['confirmed'] = bool(len(last)==2 and all(v['measured']['action']=='in_band'
            and v['physical']['span'] and v['physical']['span']['agrees']
            and v['physical']['outer_stable'] for v in last))
    return out


def continuation(exp,batch,d,r,second,extended,nodes):
    steps = dict(zip(control.EXTRA,control.STEPS,strict=True),staged=280,staged_confirm=281)
    with patch.object(live,'ORDER',session.tracked.ORDER),patch.dict(live.source.STEPS,steps):
        held,_ = mechanical.base.holds(exp,batch,d,r,second,nodes)
    timing.prior.recoveries(d,second,held)
    event = r['checkpoints'].get('visual_bite')
    path = mechanical.optical_motion(exp,exp.OUT/d['slot'],batch,d,dict(r,moves=r['moves'][:13]),second,
                                     event and event['edges'])
    check(list(extended)==list(d['cycles']),'missing continuation')
    model,limits,protocol = exp.first.reach.constants()
    pose = batch['station']
    settings = batch['binding']['settings']
    cursor = min(13,len(r['moves']))
    for key,repeat in extended.items():
        n,cycle = int(key),d['cycles'][key]
        tags = chain.tags(n)
        check(cycle.get('approach')==chain.approach(d,n,pose,model,limits)
              and list(cycle['hold'])==list(repeat['hold'])==list(tags[:len(repeat['hold'])])
              and list(cycle['images'])==list(repeat['images']),'changed motion or observation schedule')
        for i,(tag,event) in enumerate(cycle['hold'].items()):
            fresh = repeat['hold'][tag]
            row = d[tag]
            step = clock.base_step(n)+chain.STEPS[i]
            old.shutter.validate(row['shutter'],d['pair']['sensor'],row['stamp'],5+8*n+i,'work')
            session.session(row['lens'],5+8*n+i)
            observation = fresh['reply']['current']
            view = live.source.sensor.visibility.inspect(observation)
            ok = fresh['timing']['functional']
            check(all(event.get(k)==fresh.get(k) for k in ('reply','ids','adjacent','initial_reply'))
                  and event['timing']==live.clock.assess(ok,event['timing']['ms'])
                  and event['ids'][0]==held['arrival']['ids'][0] and step==row['steps']
                  and row['stamp']==r['monitor'][step-1]['time_s']
                  and (ok or not row['consumed'] and step==len(nodes) and not r['passed']),
                  'unreproduced support or continued after refusal')
            physical = live.source.review.grade(observation['measurement'],nodes[143],nodes[step-1])
            held[tag] = dict(event['timing'],ids=event['ids'],action=view['action'],rows=view['rows'],
                             physical=physical,verified=bool(ok and view['good'] and physical and physical['agrees']))
            if not ok:
                break
            frame = cycle['images'][tag]
            check(frame['result']==repeat['images'][tag]['result'] and frame['result']['digest']==row['digest']
                  and row['clock']==live.clock.assess(row['consumed'],row['clock']['ms']),'changed shot')
            if row['consumed']:
                if i<4:
                    chain.path.observe(frame,row,pose,model,'near')
                else:
                    check(row['decision']==chain.inspect(row,frame,cycle['proof'],n,i,pose,model),
                          'changed blade reading')
            else:
                check(not r['passed'] and len(nodes)==step,'continued without an image')
        if 'near' in cycle:
            check(cycle['near']==chain.near(d,n,pose,model,limits,protocol,settings),'changed near plan')
        if 'proof' in cycle:
            check(cycle['proof']==chain.prepare(d,n,pose,model,limits),'changed staged plan')
        before = bridge.confirmation(d) if n==2 else d[chain.VISITS[n]]['guards'][-1]['arms']
        for i,action in enumerate(cycle['actions']):
            dt,j,duration,jaw = chain.ACTIONS[i]
            start = clock.base_step(n)+dt
            end = start+duration
            after = action['after']
            check(j<=len(cycle['hold']) and all(d[k]['consumed'] for k in tags[:j])
                  and action['before']==before and action['position']==15+10*(n-2)+i
                  and action['serial']==4+8*n+j and action['start']==r['monitor'][start-1]['time_s']
                  and action['end']==r['monitor'][end-1]['time_s'] and action['steps']==end
                  and action['value']==chain.motion(cycle,i) and all(after[a]==before[a] for a in ARMS)
                  and np.allclose(after['psm2']['joints'],.5 if i in (2,3) else 0.,rtol=0.,atol=1.e-6),
                  'changed motion receipt')
            if jaw is None:
                rec = r['moves'][cursor]
                cursor += 1
                check(rec['q']==action['value'] and rec['accepted'] and rec['closed']==(i!=3)
                      and np.allclose(after['psm2']['q'],rec['q'],atol=1.e-6,rtol=0.),'different travel')
            else:
                check(before['psm2']['q']==after['psm2']['q'],'tool moved during jaw actuation')
            before = after
    check(cursor+int('withdrawal' in d)==len(r['moves']),'unexplained motion')
    return held,path


@contextmanager
def schedule(d):
    ticks = bridge.pause(d) if 'recovery' in d else 0
    check(type(ticks) is int and 0<=ticks<=164 and (not d['cycles'] or d['recovery']['complete']),
          'unregistered pause')
    cuts = (195,299,403+ticks,507+ticks)
    with (patch.object(clock,'PAUSE',ticks),patch.object(chain,'approach',bridge.approach),
          patch.multiple(timing,AT=cuts,FINISH=576+ticks),patch.object(resume.direction,'AT',cuts)):
        yield


def verify_restart(d,r,repeat,nodes,tcp,u,case,station,constants):
    end = d.get('recovery',{}).get('steps',len(nodes))
    check(0<end<=len(nodes),'missing support prefix')
    with patch.object(independent,'score_recovery',recovery):
        rec = independent.recovery(d,r,repeat['support'],nodes[:end],tcp[:end],u,case)
    rec.update(restarted=False,images=[],end=end)
    if not d.get('recovery',{}).get('complete'):
        check(not d['cycles'] and 'resume' not in d and not repeat['restart'] and end==len(nodes)
              and not d['released'] and d['closures']<=2,'continued after unconfirmed support')
        return rec
    pose = bridge.confirmation(d)
    resume_row = d['resume']
    tags = d['recovery']['observed'][-2:]
    check(list(repeat['restart'])==tags==list(resume_row['images']) and
          all(resume_row['images'][t]['result']==repeat['restart'][t]['result'] for t in tags) and
          np.allclose(tcp[end-1:],tcp[end-1],rtol=0.,atol=1.e-9),'different restart pixels or support motion')
    rec['images'] = [d[t]['digest'] for t in tags]
    if 'plan' not in resume_row:
        check(not d['cycles'] and end==len(nodes) and not r['passed'],'continued without resume plan')
        try:
            bridge.approach(d,2,station,*constants[:2])
        except ValueError as exc:
            check(str(exc)==r['error'],'unexplained restart refusal')
            return rec
        raise ValueError('unreproduced restart refusal')
    check(resume_row['plan']==bridge.approach(d,2,station,*constants[:2])==d['cycles']['2']['approach']
          and d['cycles']['2']['actions'][0]['before']==pose,'unverified third stroke approach')
    rec.update(restarted=True,travel_mm=resume_row['plan']['travel_mm'])
    return rec


def evaluate(exp,name,batch,first,second,extra,repeat,runtime):
    folder = exp.OUT/name
    d,r = read(folder/'run.json'),read(folder/'result.json')
    with schedule(d):
        stats,nodes,tcp,axes = timing.support(exp,folder,d,r,batch)
        check(len(r['rcm'])==4 and len(nodes)==len(r['monitor']) and not r['tissue']['torn'],
              'invalid physical monitoring')
        with patch.object(old.stage,'receipts',timing.entry_receipts):
            history = base.review6.initial(exp,folder,batch,d,r,first,runtime,nodes,axes)
        constants = exp.first.reach.constants()
        args = batch['station'],*constants,batch['binding']['settings']
        rec = verify_restart(d,r,repeat,nodes,tcp,axes[0],bridge.conditions(batch)[name],args[0],constants)
        more = extra.get('cycles',{})
        held,_ = resume.continuation(exp,batch,d,r,second,more,nodes)
        placement.audit.previous.support(d,more,nodes,held)
        if all(d.get(k,{}).get('consumed') for k in placement.KEYS):
            held[placement.KEYS[-1]]['third_fit'] = placement.compare(d,*args)
        visits = base.previous.previous.paired(exp,batch,d,second,extra)
        for key,v in visits.items():
            wide = d[key]['wide']
            if key=='fifth':
                v['distal'] = wide.get('distal')
                v['narrow_interval'] = d[key]['narrow']['result'].get('bounds_mm')
            v['times'] = v['performance']['times']
        damage = resume.damage(exp,folder,d,r,nodes,axes)
        item = dict(outcome=r['outcome'],error=r.get('error'),support=stats,recovery=rec,
                    damage=damage,closures=d['closures'],entry=history,hold=held,visits=visits,
                    withdrawn=bool('withdrawal' in d and d['ready']),released=timing.terminal(d,r,len(nodes)))
        for key,c in d['cycles'].items():
            if 'proof' in c:
                check(all(c['images'][tag]['result']==more[key]['images'][tag]['result']
                          for tag in chain.tags(int(key))[:4]),'unreproduced late proof')
        if 'near' in d['cycles'].get('3',{}):
            verdict = d['fourth']['verdict']
            online = dict(d,fourth=dict(d['fourth'],verdict=dict(verdict,token=tuple(verdict['token']))))
            check(resume.local.near(online,3,*args)==d['cycles']['3']['near'],'unverified fourth plan')
        item['verified'] = verified(item)
        check(not item['verified'] or timing.verified(item),'inconsistent full-path grade')
        return item


def successful_hold(rec):
    active = rec['scenario']=='relax_large'
    shots = rec['shots']
    return bool(rec['confirmed'] and rec['injected']==active and 2<=len(shots)<=8
        and all(x['consumed'] and x['clock']['functional'] and x['physical']['span']
                and x['physical']['span']['agrees'] for x in shots)
        and all(x['physical']['outer_stable'] and x['hd']['action']==x['transverse']['action']==
                x['measured']['action']=='in_band' for x in shots[-2:])
        and [x['decision']['transition'] for x in shots[-2:]]==['CONFIRM_SECOND_READ','COMPLETE']
        and len(rec['events'])==rec['movement']['verified_pairs']*2
        and (0<rec['updates']<=4 and 0.<rec['requested_mm']<=1.5 and len(rec['events'])>10 if active
             else not rec['events'] and rec['updates']==rec['requested_mm']==0))


def verified(row):
    rec,s = row['recovery'],row['support']
    return bool(successful_hold(rec) and rec['restarted'] and len(set(rec['images']))==2
        and row['outcome']=='completed' and row['released'] and row['withdrawn'] and row['closures']==4
        and s['steps']==rec['end']+223 and s['max_drift_mm']<=.5
        and all(s[a]['deepest_mm']>=2.5 and s[a]['retained']>=3 and s[a]['min_deep_nodes']>=2 for a in ARMS)
        and row['damage']['exact'] and row['damage']['lost']==18 and not row['damage']['off_centre']
        and len(row['damage']['events'])==4 and all(x['passed'] and x['exact'] for x in row['damage']['events'])
        and list(row['visits'])==list(chain.VISITS) and all(v['matched'] for v in row['visits'].values())
        and len(row['hold'])==34 and all(v['verified'] for v in row['hold'].values())
        and len(row['entry'])==8 and all(v['functional'] and v['accurate'] for v in row['entry'].values()))


def summarize(rows,batch):
    cases = bridge.conditions(batch)
    check(list(rows)==list(SLOTS)==list(cases),'missing registered slot')
    for name,r in rows.items():
        rec = r['recovery']
        check(rec['scenario']==cases[name].scenario and rec['slot']==cases[name].slot
              and r['verified']==verified(r) and (r['closures']<=2 or rec['restarted'])
              and r['closures']==len(r['damage']['events']) and (not r['released'] or r['withdrawn']),
              'invalid integrated outcome')
    results = list(rows.values())
    shots = [s for r in results for s in r['recovery']['shots']]
    commands = [s for s in shots if s.get('decision',{}).get('transition')=='RECOVER_TENSION']
    wrong = [s for s in commands if not s['physical']['span'] or not s['physical']['span']['agrees']]
    passed = sum(r['verified'] for r in results)
    return dict(attempts=len(results),steps=sum(r['support']['steps'] for r in results),
        closures=sum(r['closures'] for r in results),exact=sum(x['exact'] for r in results for x in r['damage']['events']),
        off_axis=sum(bool(r['damage']['off_centre']) for r in results),
        min_deepest_mm=min(r['support'][a]['deepest_mm'] for r in results for a in ARMS),
        exposures=len(shots),support_200_ms=sum(x['clock']['timely_200_ms'] for x in shots),
        injected=sum(r['recovery']['injected'] for r in results),active_requests=len(commands),
        incorrect_requests=len(wrong),confirmed=sum(successful_hold(r['recovery']) for r in results),
        resumed=sum(r['recovery']['restarted'] for r in results),
        complete_cuts=sum(r['damage']['lost']==18 and r['damage']['exact'] for r in results),
        released=sum(r['released'] for r in results),verified=passed,
        active_verified=sum(r['verified'] and r['recovery']['injected'] for r in results),
        refused={k:r['error'] for k,r in rows.items() if not r['verified']},
        passed=passed==4 and not wrong,qualification=False)


def score(exp,pin):
    batch,first,second,extra,repeat = replay.verify(exp,pin)
    check(all(sha(exp.ROOT/p)==h for p,h in batch['acquisition_sources'].items()),'changed sources')
    runtime = old.stage.native.LuaRuntime()
    with (entry.development(),resume.current.development(),resume.local.development(),
          patch.object(resume.consensus,'core',continuation),patch.object(exp.gate,'valid',live.functional),
          patch.dict(old.shutter.VIEWS,work=old.window.VIEW),patch.dict(old.host.packet.VIEWS,work=old.window.VIEW)):
        rows = {n:evaluate(exp,n,batch,first[n],second[n],extra[n],repeat[n],runtime) for n in SLOTS}
    report = summarize(rows,batch)
    replay.verify(exp,pin)
    out = exp.OUT/'recovery'
    emit(out/'scores.json',rows)
    emit(out/'summary.json',dict(report,physical=sha(exp.OUT/'lock.json'),lock=pin,scores=sha(out/'scores.json'),
              scorer=sha(Path(__file__)),timing=sha(Path(timing.__file__))))
    print(report,flush=True)
    print('seal',sha(out/'summary.json'),flush=True)
