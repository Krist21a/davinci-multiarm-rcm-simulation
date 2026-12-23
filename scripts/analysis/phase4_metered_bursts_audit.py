"""Verify each optical request and the changing schedule before inspecting any material spans."""
from dataclasses import replace
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]

import run_phase4_optical_bursts_v4 as trial
import phase4_optical_bursts_audit as audit
from phase4_optical_bursts_audit import (HOME,DATA,SLOTS,read,sha,check,frame,live,bridge,spans,stress,
                                          clean,capture,PREV,ARMS)
from phase4_equal_bursts_audit import sequence
from phase4_burst_receipts import score
from phase4_reacquire_audit import compact
from run_phase4_optical_bursts_v4 import task


def timing(split):
    counts = (12,12,6,3) if split else (12,12,9)
    ticks,epochs,begin = [414,415],[30,30],[0]
    for n in counts:
        ticks.append(ticks[-1]+2*n+1)
        epochs.append(epochs[-1]+n)
        begin.append(begin[-1]+n)
    ticks.append(ticks[-1]+1)
    epochs.append(epochs[-1])
    return ticks,epochs,begin


def abbreviated(gates):
    return len(gates)>=3 and gates[2]['decision']['reason']=='pull' and len(
        gates[2]['decision']['verdict']['micro_m'])==2


def expected(plan,gates):
    split = abbreviated(gates)
    ticks,epochs,begin = timing(split)
    parts = sequence(plan,'independent','nominal') if plan is not None else []
    path = []
    for i,g in enumerate(gates):
        d = g['decision']
        if d['reason']!='pull':
            continue
        v = d['verdict']
        caps = v['micro_m']
        check(i<len(begin)-1 and len(path)==begin[i] and d['allowed'] and task.dual.match(v,g['view'])
              and 3*len(caps)==begin[i+1]-begin[i] and abs(sum(caps)-v['requested_m'])<1.e-15,
              'different grant sequence')
        if split and i>=2:
            amount = min(.3,1.5*gates[2]['decision']['verdict']['e_out_mm'])
            mm = amount if i==2 else .3-amount
            n = 6 if i==2 else 3
            check(.18<amount<.3 and abs(mm-v['requested_m']*1000.)<1.e-12,'incorrect split')
            path.extend((ticks[i+1]+2*j,mm/n,mm/n) for j in range(n))
        else:
            path.extend(parts[begin[i]:begin[i+1]])
        for j,cap in enumerate(caps):
            index = begin[i]+3*j
            check(0.<cap<=.00015 and all(sum(x[k] for x in path[index:index+3])<=1000.*cap+1.e-12
                                          for k in (1,2)),'unsupported amount')
    if path:
        travel = np.sum(np.array(path)[:,1:],axis=0)
        check((travel<=np.array(plan['moves']['independent'])+1.e-12).all() and
              (len(path)<33 or np.allclose(travel,plan['moves']['independent'],rtol=0.,atol=1.e-12)),
              'altered optical totals')
    return path


def readout(folder,files,d,ask):
    rec = d['recovery']
    keys = rec['observed']
    check(2<=len(keys)<=7 and keys==['recovery_'+str(i) for i in range(len(keys))] and
          d['second_park']['steps']==353 and d['observations']['arrival']['steps']==144,'incomplete images')
    ref = frame(folder,files,d,'arrival')
    axis = d['observations']['arrival']['call']['result']
    reference,anchor = live.measurement(ask,None,ref)
    check(anchor['reply']==d['hold']['arrival']['reply'] and anchor['ids']==d['hold']['arrival']['ids'],
          'unbound reference')
    shots = [capture(folder,files,d,i) for i in range(len(keys)+1)]
    events = []
    with bridge.transverse.optical.channel() as host:
        measure = bridge.transverse.combined(host,ref,axis)
        for i,k in enumerate(keys):
            q = d[k]
            _,event = measure(ask,reference,shots[i+1][0])
            check(q['before']==q['after'] and q['steps']==q['before']['tick']
                  and q['event']['ids']==event['ids'] and q['event']['reply']==event['reply'] and
                  q['digest']==event['reply']['current']['transverse']['ids'][1],'unreproduced width')
            events.append(event)
    ids = [axis['digest']]+[task.camera.optics.fingerprint(x) for pair in shots for x in pair]
    check(len(ids)==len(set(ids)),'repeated exposure')
    a = task.optical_input(axis,anchor,ref,shots[:3],ids[:7],events[:2])
    check(all(a[k]==rec['input'][k] for k in ('choice','visual')),'unreproduced movement estimate')
    answer = dict(images=ids,allocation=a['visual'],first=a['choice'],observations=[compact(e) for e in events],
                  initial_ms=rec['input']['ms'],gates=[],bursts=0,end=a['choice']['reason'])
    ticks,epochs,begin = timing(False)
    check(all(d[k]['steps']==ticks[i] and d[k]['before']['epoch']==epochs[i]
              for i,k in enumerate(keys[:2])),'different initial reads')
    if a['choice']['first_mm'] is None:
        check(len(keys)==2 and not rec['gates'] and rec['end']==answer['end'],'move after no estimate')
        return answer
    inst = bridge.optical.Instant
    policy = task.confirmation.Recovery(anchor['ids'][0],inst(**d[keys[0]]['before']))
    estimate = a['visual']['estimate']
    check(len(rec['gates'])==len(keys)-1,'missing gate')
    for i,log in enumerate(rec['gates']):
        key = keys[i+1]
        at = inst(**d[key]['before'])
        view = task.dual.read_pair(axis,anchor['reply'],[ref,*shots[0],*shots[i+2]],task.channel.reader.calibration()[1])
        check(i+1<len(ticks) and at.tick==ticks[i+1] and at.epoch==epochs[i+1],'unexpected observation')
        try:
            v = policy.consume(events[i+1],task.clock(at),task.clock(at))
        except ValueError as exc:
            choice = dict(verdict=None,reason=str(exc),allowed=False)
        else:
            if not task.dual.match(v,view):
                why = 'dual_veto'
            elif i<len(begin)-1:
                if v['transition']!='RECOVER_TENSION':
                    why = 'no_pull'
                else:
                    if i==2 and len(v['micro_m'])==2:
                        ticks,epochs,begin = timing(True)
                    candidate = dict(key=key,view=view,decision=dict(reason='pull',allowed=True,verdict=v))
                    try:
                        expected(estimate,answer['gates']+[candidate])
                    except ValueError:
                        why = 'exceeds_request'
                    else:
                        why = 'pull'
            elif v['transition']==('CONFIRM_SECOND_READ' if i==len(begin)-1 else 'COMPLETE'):
                why = 'confirm'
            else:
                why = 'no_confirmation'
            choice = dict(reason=why,verdict=v,allowed=why in ('pull','confirm'))
        check(log['key']==key and view['images']==ids[:3]+ids[5+2*i:7+2*i] and
              all(log['view'][k]==v for k,v in view.items() if k!='ms')
              and clean(choice)==clean(log['decision']),'different control decision')
        answer['gates'].append(dict(key=key,decision=clean(choice),view=view))
        if not choice['allowed']:
            check(i==len(keys)-2,'extra action after veto')
            answer['end'] = choice['reason']
            break
        if choice['reason']=='pull':
            # The optical ledger records one grant per waypoint of three paired increments.
            def waypoint(step,now):
                return replace(now,epoch=now.epoch+1,tick=now.tick+6,stamp=now.stamp+.30)
            policy.execute(choice['verdict'],task.clock(at),waypoint)
            answer['bursts'] += 1
    else:
        check(len(keys)==len(ticks) and policy.done and policy.updates==len(begin)-1,'incomplete confirmation')
        answer['end'] = 'confirmed'
    check(rec['end']==answer['end'],'changed terminal reason')
    return answer


def commands(raw,events,tcp,u):
    path = expected(raw['allocation']['estimate'],raw['gates'])
    count = len(path)
    check(len(events)==2*count,'unrequested motion')
    travel = np.zeros(2)
    errors = []
    j = 0
    for t in range(415,len(tcp)):
        if j<count and t==path[j][0]:
            delta = np.array(path[j][1:])*.001
            travel += delta
            check(np.all((delta>0)&(delta<=.00005+1.e-15)) and np.max(travel)<=.0015+1.e-15,
                  'changed travel bounds')
            check(t+2<=len(tcp),'incomplete physical response')
            proof = task.readback(tcp[414],u,travel,tcp[t+1])
            for k,a in enumerate(ARMS):
                e = events[2*j+k]
                check(e['kind']==a and e['closures']==2 and e['closed'] and e['readback'] and e['accepted']
                      and e['start']==t and e['end']==t+2 and abs(e['step_m']-delta[k])<1.e-15
                      and np.shape(e['q'])==(6,) and np.isfinite(e['q']).all() and
                      abs(e['net_mm']-proof['displacement_mm'][k])<1.e-8 and
                      abs(e['residual_mm']-proof['distance_mm'][k])<1.e-8,'unverified paired command')
            j += 1
        errors.extend(task.readback(tcp[414],u,travel,tcp[t])['distance_mm'])
    check(j==count and len(errors)==2*(len(tcp)-415),'missing transaction')
    return dict(pairs=count,travel_mm=(1000.*travel).tolist(),error_mm=max(errors,default=0.))


def compare(n,raw,batch,files):
    p = trial.OUT/n
    old = read(HOME/PREV/'lock.json')
    def get(k,original=False):
        path = (DATA/PREV/n if original else p)/k
        check(sha(path)==(old if original else files)[n+'/'+k],'changed physical input')
        return path
    d,r = read(get('run.json')),read(get('result.json'))
    check(sha(trial.OUT/'registration.json')==d['registration_sha256']==r['batch_sha256'] and
          d['slot']==n and r['run_sha256']==sha(get('run.json')) and
          r['dedicated']['exited'] and r['dedicated']['ports_free'] and
          r['plain']['removed']==['psm2_TipMarker'] and r['plain']['axis_spheres']==0 and
          r['plain']['skins']==[1196,144] and not r['truth'].get('mechanical_cut_planning')
          and not d['released'] and not d['returned'] and not d['cycles'] and not d['authorized']
          and r['support_sha256']==sha(get('support.npz')) and r['final_sha256']==sha(get('final.json'))
          and r['passed']==(r['outcome']=='completed') and r['outcome']==read(trial.OUT/'outcomes.json')[n],
          'invalid experiment')
    row = dict(verified=False,observation=raw)
    if not r['passed'] or not raw:
        return dict(row,reason=r.get('error') or 'incomplete')
    ctrl,base = read(get('result.json',True)),read(get('run.json',True))
    rec = d['recovery']
    check('reacquire' not in batch['binding'] and 'playback' not in rec and
          r['controller_sha256']==r['physics_sha256']==batch['controllers']['monitored'] and
          d['seed']==base['seed'] and d['restored'] and r['plain']==ctrl['plain'] and
          d['state']=='SUPPORT_CONFIRMED_CLOSED' and d['closed'] and d['closures']==2 and
          not d['ready'] and r['phase']=='complete' and all(r[k][:415]==ctrl[k][:415] for k in ('monitor','tracking'))
          and not r['tissue']['torn'] and r['tissue']['cut_events']==ctrl['tissue']['cut_events']
          and [e['constraints'] for e in r['tissue']['cut_events']]==[6,4]
          and r['checkpoints']['visual_field']['edges']==ctrl['checkpoints']['visual_field']['edges']
          and r['checkpoints']['visual_field']['edges']['newly_dead_edges']==10
          and len(r['rcm'])==4 and all(x['failures']==x['collision_blocks']==0 and x['max_drift_m']<=.0005
          for x in r['rcm']),'changed cutter, controller or protection')
    with np.load(get('support.npz'),allow_pickle=False) as h,np.load(get('support.npz',True),allow_pickle=False) as b:
        x,tcp,u,v = (h[k] for k in ('nodes','tcp','u','v'))
        check(all(np.array_equal(h[k][:415],b[k][:415]) for k in ('nodes','tcp'))
              and all(np.array_equal(h[k],b[k]) for k in ('u','v')),'different mechanical prefix')
        prefix = min(439,len(tcp))
        same = bool(np.array_equal(tcp[:prefix],b['tcp'][:prefix]) and np.array_equal(x[:prefix],b['nodes'][:prefix]))
    ticks,epochs,begin = timing(abbreviated(raw['gates']))
    count = len(rec['observed'])
    check(len(x)==len(tcp)==len(r['monitor'])==len(r['tracking'])==rec['steps']==ticks[count-1]
          and rec['complete'] and rec['end']==raw['end'] and rec['epoch']==30+begin[raw['bursts']]
          and all(rec[k]==base['recovery'][k] for k in ('events','levels_um','initial','axis'))
          and raw['images'][:7]==read(HOME/PREV/'audit/scores.json')[n]['observation']['paired'][:7],
          'unmatched disturbance or endpoint')
    status = commands(raw,rec['increments'],tcp,u)
    for i,k in enumerate(rec['observed']):
        a,t = d[k],ticks[i]
        check(a['steps']==a['before']['tick']==t and a['before']['closed'] and a['before']['parked'] and
              a['before']['closures']==2 and a['before']['sensor']==a['shutter']['sensor']==d['third']['sensor']
              and a['before']['stamp']==a['stamp']==a['shutter']['stamp']==r['monitor'][t-1]['time_s']
              and a['arms']['psm2']==d['third']['guards'][-1]['arms']['psm2'] and a['main_serial']==20 and
              a['shutter']['serial']==i+1 and a['shutter']['entropy']==[d['seed'],353,i+1]
              and a['digest']==raw['images'][3+2*i],'different camera state')
    if raw['end']=='confirmed':
        check(count==len(ticks) and np.array_equal(tcp[-3],tcp[-2]) and np.array_equal(tcp[-2],tcp[-1])
              and d[rec['observed'][-2]]['arms']==d[rec['observed'][-1]]['arms'],'moving final confirmation')
    trace = stress.actual_contacts(r,x,tcp,u,v)
    for arm in ARMS:
        check(len(set.intersection(*(set(row[arm]['ids']) for row in r['tracking'])))>=3 and
              all(sorted(q[arm]['ids'])==sorted(c['node'] for c in item['contacts'][arm])
                  for q,item in zip(r['tracking'],r['monitor'],strict=True)),'unverified grip')
    for t,item in enumerate(trace,354):
        check(t==item['tick'] and r['monitor'][t-1]['closures']==2 and
              all(len(item[a]['deep'])>=2 and item[a]['state']=='stable' and item[a]['drift_mm']<.15
                  and len(r['monitor'][t-1]['health'][a]['retained'])>=3 and
                  r['tracking'][t-1][a]['deepest_mm']>=2.5 for a in ARMS),'lost contact')
    earlier = trial.previous
    prior = read(HOME/earlier.ID/'audit/scores.json')[n]
    limit = prior['steps']
    refpath = DATA/earlier.ID/n/'support.npz'
    check(sha(refpath)==read(HOME/earlier.ID/'lock.json')[n+'/support.npz'],'unbound paired control')
    with np.load(refpath,allow_pickle=False) as before:
        paired = bool(len(x)>=limit and np.array_equal(x[:limit],before['nodes']) and
                      np.array_equal(tcp[:limit],before['tcp']) and
                      raw['images'][:len(prior['observation']['images'])]==prior['observation']['images'])
    return dict(row,verified=True,paired=paired,previous_steps=limit,steps=len(x),cuts=2,matched=same,commands=status,
                spans={str(t):spans(x[143],x[t-1]) for t in ticks[:count]},
                max_rcm_mm=1000.*max(a['max_drift_m'] for a in r['rcm']),
                min_second_mm=min(y[a]['second_mm'] for y in trace for a in ARMS),
                max_slip_mm=max(y[a]['drift_mm'] for y in trace for a in ARMS))


def summarize(rows):
    check(list(rows)==list(SLOTS),'missing trial')
    ok = [r for r in rows.values() if r['verified']]
    recovered = confirmed = fired = false = 0
    for r in ok:
        raw = r['observation']
        gates = raw['gates']
        ticks,epochs,begin = timing(abbreviated(gates))
        path = expected(raw['allocation']['estimate'],gates)
        check(len(path)==r['commands']['pairs'] and (not path or np.allclose(
              np.array(path)[:,1:].sum(0),r['commands']['travel_mm'],atol=1.e-12,rtol=0.)),
              'inconsistent total')
        keys = list(r['spans'])
        check(keys==[str(t) for t in ticks[:len(keys)]] and len(keys)==len(raw['observations'])
              and r['steps']==int(keys[-1]) and r['cuts']==2 and r['commands']['error_mm']<=.01 and
              r['max_rcm_mm']<=.5 and r['max_slip_mm']<.15 and r['min_second_mm']>=2.5
              and r['commands']['pairs']==begin[raw['bursts']] and
              len(raw['images'])==len(set(raw['images']))==3+2*len(keys),'invalid trial evidence')
        decisions = [g['decision'] for g in gates]
        check(len(gates)==(len(keys)-1 if raw['first']['first_mm'] is not None else 0)
              and all(v['allowed'] for v in decisions[:-1])
              and raw['bursts']==sum(v['reason']=='pull' for v in decisions)
              and all(v['allowed']==(v['reason'] in ('pull','confirm')) for v in decisions),'action after stop')
        if raw['end']=='confirmed':
            check(len(keys)==len(ticks) and [d['reason'] for d in decisions]==['pull']*(len(begin)-1)+['confirm']*2 and
                  all(v['normal'] for v in raw['observations'][-2:]),'missing final evidence')
            confirmed += 1
        else:
            check((decisions and not decisions[-1]['allowed'] and decisions[-1]['reason']==raw['end'])
                  or (not decisions and raw['first']['first_mm'] is None),'invalid stop')
        for i,d in enumerate(decisions):
            if d['reason']=='pull':
                fired += 1
                false += int(not all(x['action']=='would_pull' for x in r['spans'][keys[i+1]].values()))
        healthy = keys[-2:]==[str(t) for t in ticks[-2:]] and all(m['action']=='in_band' for t in keys[-2:]
                                                    for m in r['spans'][t].values())
        recovered += int(healthy and raw['end']=='confirmed')
    return dict(attempts=len(rows),verified=len(ok),matched=sum(r['matched'] for r in ok),
                paired=sum(r['paired'] for r in ok),
                partial=sum(abbreviated(r['observation']['gates']) for r in ok),
                balance=sum(r['observation']['bursts']==4 for r in ok),
                steps=sum(r['steps'] for r in ok),cuts=2*len(ok),requests=fired,not_all_inward=false,
                pairs=sum(r['commands']['pairs'] for r in ok),confirmed=confirmed,recovered=recovered,
                first_200_ms=sum(r['observation']['initial_ms']<=200. for r in ok),
                max_slip_mm=max((r['max_slip_mm'] for r in ok),default=None),
                min_second_mm=min((r['min_second_mm'] for r in ok),default=None),
                authority=False,qualification=False,independent_trials=0)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'supply live or optical seal')
    with patch.multiple(audit,trial=trial,REPORT=trial.REPORT,task=task,readout=readout,
                        compare=compare,summarize=summarize):
        (audit.predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
