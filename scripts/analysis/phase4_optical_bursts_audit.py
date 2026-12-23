"""Reprocess the seven-field estimate and each subsequent decision before physical scoring."""
from dataclasses import replace
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import run_phase4_optical_bursts_v1 as trial
from run_phase4_optical_bursts_v1 import ROOT,HOME,DATA,SLOTS,REPORT,task,read,sha,emit,check
from phase4_reacquire_audit import frame,live,replay,bridge,wide,instant,lock,compact,stress
from phase4_pull_cadence import spans
from phase4_uneven_response_audit import sequence
import phase4_tooth_views_audit as control

PREV = control.trial.ID
ARMS = task.drive.ARMS


def plan(pin):
    p = trial.OUT
    cfg = read(trial.SPEC)
    check(sha(p/'lock.json')==pin and trial.seal()==read(p/'lock.json') and
          trial.registration()==read(p/'registration.json'),'changed live capture')
    for name,key in ((PREV+'/audit','reference'),('phase4_tooth_request_v1','first')):
        b = HOME/name
        check(sha(b/'summary.json')==cfg[key] and read(b/'summary.json')['scores']==sha(b/'scores.json'),
              'changed comparison')
    check(sha(HOME/PREV/'lock.json')==read(HOME/PREV/'audit/start.json')['physical']==sha(DATA/PREV/'lock.json'),
          'changed playback control')
    paths = [Path(__file__),Path(trial.__file__),Path(task.__file__),Path(task.channel.__file__),
             Path(stress.__file__),Path(task.confirmation.__file__),Path(control.optics.__file__),
             ROOT/'scripts/analysis/phase4_pull_cadence.py',ROOT/'scripts/analysis/phase4_uneven_response_audit.py']
    if hasattr(trial,'AUDITOR'):
        paths.append(trial.AUDITOR)
    return dict(id=trial.ID,spec=trial.PIN,physical=pin,controls=cfg,qualification=False,independent_trials=0,
                authority=False,inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
                design='Recompute all seven optical inputs and every later direct and dual veto. '
                'Simulate only the logical policy ledger until sealed. Score all movement receipts '
                'and refusals against the paired physical prefix. A completed trial includes stops. '
                'Require the two stationary optical confirmations and three actual spans for recovery. '
                'Neither criterion grants a third stroke.')


def clean(decision):
    v = decision['verdict']
    if v is None:
        return decision
    return dict(decision,verdict={k:x for k,x in v.items() if k not in ('clock','all_timely_200_ms')})


def capture(folder,files,d,i):
    hd,k = ('second_park' if not i else 'recovery_'+str(i-1)),task.dual.key(i)
    x,y = d[hd],d[k]
    images = frame(folder,files,d,hd),wide.load(folder,files,k)
    if i<=4:
        at = instant(y)
        task.camera.check_proof(y['before'],at,y['before']['target'])
        check(at.tick==x['steps'] and at.stamp==x['stamp'] and y['entropy']==[d['seed'],353,i],
              'stale wide image')
    else:
        task.dual.wide.validate(y['before'],d['third'],x['stamp'])
        check(y['steps']==x['steps'] and y['stamp']==x['stamp']
              and y['entropy']==[d['seed'],task.dual.wide.fixture.START,i],'stale confirmation')
    check(y['before']==y['after'] and y['lens']['restored'] and y['lens']['original']==y['lens']['final']
          and y['serial']==i and y['hd']==hd and y['paired_digest']==x['digest']
          and y['digest']==task.camera.optics.fingerprint(images[1]),'unmatched image')
    return images


def readout(folder,files,d,ask):
    rec = d['recovery']
    keys = rec['observed']
    check(2<=len(keys)<=6 and keys==['recovery_'+str(i) for i in range(len(keys))] and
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
            check(q['steps']==task.TICKS[i] and q['before']==q['after'] and q['before']['epoch']==task.EPOCHS[i]
                  and q['event']['ids']==event['ids'] and q['event']['reply']==event['reply'] and
                  q['digest']==event['reply']['current']['transverse']['ids'][1],'unreproduced width')
            events.append(event)
    ids = [axis['digest']]+[task.camera.optics.fingerprint(x) for pair in shots for x in pair]
    check(len(ids)==len(set(ids)),'repeated exposure')
    a = task.optical_input(axis,anchor,ref,shots[:3],ids[:7],events[:2])
    check(all(a[k]==rec['input'][k] for k in ('choice','visual')),'unreproduced movement estimate')
    answer = dict(images=ids,allocation=a['visual'],first=a['choice'],observations=[compact(e) for e in events],
                  initial_ms=rec['input']['ms'],gates=[],bursts=0,end=a['choice']['reason'])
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
        choice = task.decision(policy,events[i+1],at,view,estimate,i)
        check(log['key']==key and view['images']==ids[:3]+ids[5+2*i:7+2*i] and
              all(log['view'][k]==v for k,v in view.items() if k!='ms')
              and clean(choice)==clean(log['decision']),'different control decision')
        answer['gates'].append(dict(key=key,decision=clean(choice),view=view))
        if not choice['allowed']:
            check(i==len(keys)-2,'extra action after veto')
            answer['end'] = choice['reason']
            break
        if i<3:
            # The optical ledger records one grant per waypoint of three paired increments.
            def waypoint(step,now):
                return replace(now,epoch=now.epoch+1,tick=now.tick+6,stamp=now.stamp+.30)
            policy.execute(choice['verdict'],task.clock(at),waypoint)
            answer['bursts'] += 1
    else:
        check(len(keys)==6 and policy.done and policy.updates==3,'incomplete confirmation')
        answer['end'] = 'confirmed'
    check(rec['end']==answer['end'],'changed terminal reason')
    return answer


def predict(pin):
    cfg = plan(pin)
    files = read(trial.OUT/'lock.json')
    rows = {}
    with (trial.optics(),trial.route.development(),patch.dict(replay.old.host.packet.VIEWS,work=replay.old.window.VIEW),
          live.instruments() as (ask,chart)):
        for n in SLOTS:
            p = trial.OUT/n
            check(sha(p/'run.json')==files[n+'/run.json'],'changed optical log')
            d = read(p/'run.json')
            rows[n] = readout(p,files,d,ask) if d.get('recovery',{}).get('complete') else None
            print(n,'observed',flush=True)
    check(cfg==plan(pin),'different camera sources')
    REPORT.mkdir(exist_ok=False)
    emit(REPORT/'start.json',cfg)
    emit(REPORT/'predictions.json',rows)
    emit(REPORT/'lock.json',lock(REPORT))
    print('seal',sha(REPORT/'lock.json'),flush=True)


def commands(raw,events,tcp,u):
    count = task.BEGIN[raw['bursts']]
    check(len(events)==2*count,'unrequested motion')
    plan = raw['allocation']['estimate']
    amounts = sequence(plan,'independent','nominal')[:count] if count else []
    path = [(task.TICKS[1+j//12]+2*(j%12),a,b) for j,(_,a,b) in enumerate(amounts)]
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
    count = len(rec['observed'])
    check(len(x)==len(tcp)==len(r['monitor'])==len(r['tracking'])==rec['steps']==task.TICKS[count-1]
          and rec['complete'] and rec['end']==raw['end'] and rec['epoch']==30+task.BEGIN[raw['bursts']]
          and all(rec[k]==base['recovery'][k] for k in ('events','levels_um','initial','axis'))
          and raw['images'][:7]==read(HOME/PREV/'audit/scores.json')[n]['observation']['paired'][:7],
          'unmatched disturbance or endpoint')
    status = commands(raw,rec['increments'],tcp,u)
    for i,k in enumerate(rec['observed']):
        a,t = d[k],task.TICKS[i]
        check(a['steps']==a['before']['tick']==t and a['before']['closed'] and a['before']['parked'] and
              a['before']['closures']==2 and a['before']['sensor']==a['shutter']['sensor']==d['third']['sensor']
              and a['before']['stamp']==a['stamp']==a['shutter']['stamp']==r['monitor'][t-1]['time_s']
              and a['arms']['psm2']==d['third']['guards'][-1]['arms']['psm2'] and a['main_serial']==20 and
              a['shutter']['serial']==i+1 and a['shutter']['entropy']==[d['seed'],353,i+1]
              and a['digest']==raw['images'][3+2*i],'different camera state')
    if raw['end']=='confirmed':
        check(count==6 and np.array_equal(tcp[-3],tcp[-2]) and np.array_equal(tcp[-2],tcp[-1])
              and d['recovery_4']['arms']==d['recovery_5']['arms'],'moving final confirmation')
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
    return dict(row,verified=True,steps=len(x),cuts=2,matched=same,commands=status,
                spans={str(t):spans(x[143],x[t-1]) for t in task.TICKS[:count]},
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
        keys = list(r['spans'])
        check(keys==[str(t) for t in task.TICKS[:len(keys)]] and len(keys)==len(raw['observations'])
              and r['steps']==int(keys[-1]) and r['cuts']==2 and r['commands']['error_mm']<=.01 and
              r['max_rcm_mm']<=.5 and r['max_slip_mm']<.15 and r['min_second_mm']>=2.5
              and r['commands']['pairs']==task.BEGIN[raw['bursts']] and
              len(raw['images'])==len(set(raw['images']))==3+2*len(keys),'invalid trial evidence')
        decisions = [g['decision'] for g in gates]
        check(len(gates)==(len(keys)-1 if raw['first']['first_mm'] is not None else 0)
              and all(v['allowed'] for v in decisions[:-1])
              and raw['bursts']==sum(v['reason']=='pull' for v in decisions)
              and all(v['allowed']==(v['reason'] in ('pull','confirm')) for v in decisions),'action after stop')
        if raw['end']=='confirmed':
            check(len(keys)==6 and [d['reason'] for d in decisions]==['pull']*3+['confirm']*2 and
                  all(v['normal'] for v in raw['observations'][-2:]),'missing final evidence')
            confirmed += 1
        else:
            check((decisions and not decisions[-1]['allowed'] and decisions[-1]['reason']==raw['end'])
                  or (not decisions and raw['first']['first_mm'] is None),'invalid stop')
        for i,d in enumerate(decisions):
            if d['reason']=='pull':
                fired += 1
                false += int(not all(x['action']=='would_pull' for x in r['spans'][keys[i+1]].values()))
        healthy = keys[-2:]==[str(t) for t in task.TICKS[-2:]] and all(m['action']=='in_band' for t in keys[-2:]
                                                    for m in r['spans'][t].values())
        recovered += int(healthy and raw['end']=='confirmed')
    return dict(attempts=len(rows),verified=len(ok),matched=sum(r['matched'] for r in ok),
                steps=sum(r['steps'] for r in ok),cuts=2*len(ok),requests=fired,not_all_inward=false,
                pairs=sum(r['commands']['pairs'] for r in ok),confirmed=confirmed,recovered=recovered,
                first_200_ms=sum(r['observation']['initial_ms']<=200. for r in ok),
                max_slip_mm=max((r['max_slip_mm'] for r in ok),default=None),
                min_second_mm=min((r['min_second_mm'] for r in ok),default=None),
                authority=False,qualification=False,independent_trials=0)


def score(pin):
    cfg = read(REPORT/'start.json')
    def verify():
        check(pin==sha(REPORT/'lock.json') and cfg==plan(cfg['physical']) and
              lock(REPORT)==read(REPORT/'lock.json') and not (REPORT/'scores.json').exists(),
              'incorrect seal or repeated grade')
    verify()
    raw = read(REPORT/'predictions.json')
    files = read(trial.OUT/'lock.json')
    batch = read(trial.OUT/'registration.json')
    rows = {n:compare(n,raw[n],batch,files) for n in SLOTS}
    result = summarize(rows)
    verify()
    emit(REPORT/'scores.json',rows)
    emit(REPORT/'summary.json',dict(result,lock=pin,scores=sha(REPORT/'scores.json')))
    print(result,flush=True)
    print('seal',sha(REPORT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'supply live or optical seal')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
