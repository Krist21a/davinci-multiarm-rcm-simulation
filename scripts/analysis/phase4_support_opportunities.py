"""Post hoc timing and ideal observability audit. No camera inference or control input."""
from pathlib import Path
import sys
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import bilateral_continuous_policy as policy
from phase4_third_joint import ROOT,HOME,DATA,SLOTS,read,sha,emit,check,lock

ID = 'phase4_support_opportunities_v1'
OUT = DATA/ID
PINS = {
    'phase4_relax_probe_v1':'a28ffbcbfe7ef8fdf97218f865c791463e0e45aed770a97382540d2807890134',
    'phase4_relax_probe_v2':'ec9fade10d534e9b48b40b565349ff5413ba413d0f87d716867d48e5729f49e5',
    'phase4_relax_probe_v4':'b059f652d1b75e6561bda412c6df64c89ebbc2a7fb977c0a1a305386dfc87fb1'}
ARMS = ('psm1','psm3')
START = 353
PERIODS = (1,3,6)
THRESHOLD = .075


def plan():
    files = [Path(__file__),Path(policy.__file__),Path(policy.geometry.__file__),
             ROOT/'scripts/task/phase4_recovery_hold.py',ROOT/'scripts/task/phase4_smooth_support.py']
    for name,pin in PINS.items():
        p = HOME/name
        s = read(p/'recovery/summary.json')
        check(sha(p/'recovery/summary.json')==pin and sha(p/'lock.json')==s['physical']
              and sha(p/'recovery/scores.json')==s['scores'],'changed rehearsal')
        files.extend([p/'lock.json',p/'recovery/summary.json',p/'recovery/scores.json'])
    return dict(id=ID,slots=SLOTS,parents=PINS,arms=list(ARMS),start=START,periods=list(PERIODS),
        warning_mm=THRESHOLD,sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='Retrospective physical observability, after seeing the alarm types and times. All '
               'sealed relax batches. V3 lacked a complete seal. Only accepted two-arm readbacks '
               'before the first stop are potential extra shutters. Never count interrupted steps '
               'or assume a shutter was taken. Freeze the event timetable before inspecting nodes. '
               'Compare every 1/3/6 completed pairs, without an extra step, against existing short '
               'stationary observations. Score each side separately. At least two consecutive alerts '
               'before the stop, report lead in simulation ticks, competing side and control alerts. '
               'Compare ideal tracking of outer material rows 4..7 at columns 1/22 relative to '
               'each tool in its tangent plane with full reference drift, each at half the slip '
               'limit, and a halving of the second best deep contact compression margin. The latter '
               'two are simulation-only diagnostics. None is a measured visual prediction. '
               'No intervention or permission. No post-alarm frame, marker, training or tuning.')


def schedule(rec):
    if not rec:
        return {}
    check(rec['checkpoint']['steps']==START,'different starting instant')
    events = rec.get('increments',rec['events'])
    if not events:
        check(rec['complete'] and rec['observed']==['recovery_0','recovery_1'],'changed controls')
        return dict(active=False,observed=2,ticks=[START+1,START+2])
    check(not rec['complete'] and not rec['observed'] and len(events)%2==0,'changed recovery')
    ticks = []
    for i in range(0,len(events),2):
        a,b = events[i:i+2]
        start = START+i
        check([a['kind'],b['kind']]==list(ARMS) and a['start']==b['start']==start and
              a['step_m']==b['step_m']<0. and a['accepted'] and b['accepted']
              and a['readback']==b['readback']==(i+2<len(events)),'changed command pair')
        if a['readback']:
            check(a['end']==b['end']==start+2,'incorrect readback')
            ticks.append(start+2)
    return dict(active=True,observed=0,ticks=ticks)


def predict():
    info = plan()
    rows = {}
    for name in PINS:
        files = read(HOME/name/'lock.json')
        for slot in SLOTS:
            p = DATA/name/slot/'run.json'
            check(sha(p)==files[slot+'/run.json'],'unsealed commands')
            rows[name+'/'+slot] = schedule(read(p).get('recovery'))
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def relative(xyz,tcp,j):
    points = xyz[4:8,(1,22)[j]]
    return ((points-tcp[j,:,3])@tcp[j,:,:3])[:,[0,2]]


def signals(nodes,tcp,u,v,monitor,layer,tick):
    k = tick-1
    sample = monitor[k]
    check(sample['step_before']==k and sample['closures']==2 and all(
          sample['health'][a]['state']=='stable' for a in ARMS),'not pre-alarm')
    deep = policy.supports(nodes[k],sample['contacts'],u,v,layer)
    values = {}
    for j,arm in enumerate(ARMS):
        delta = relative(nodes[k],tcp[k],j)-relative(nodes[START-1],tcp[START-1],j)
        margins = sorted((p['margin_mm'] for p in deep[arm]),reverse=True)
        check(len(margins)>=2 and margins[1]>0.,'unverified deep support')
        values[arm] = dict(patch_mm=float(np.median(np.linalg.norm(delta,axis=1))*1000.),
                           drift_mm=sample['health'][arm]['drift_mm'],reserve_mm=margins[1],
                           deep=len(margins))
    return values


def assess(key,timetable,saved):
    name,slot = key.split('/')
    proof = saved['recovery']
    if not timetable:
        check(proof['movement'] is None and saved['closures']==0,'missing history')
        return {}
    files = read(HOME/name/'lock.json')
    folder = DATA/name/slot
    check(all(sha(folder/f)==files[slot+'/'+f] for f in ('support.npz','result.json','run.json')),
          'changed state history')
    r = read(folder/'result.json')
    mon = r['monitor']
    active,ticks = timetable['active'],timetable['ticks']
    support = saved['support']
    check(active==(proof['scenario']=='relax_large') and len(proof['shots'])==timetable['observed']
          and (not active or len(ticks)==proof['movement'].get('physical_pairs',0))
          and len(mon)==support['steps']==support['tracked']+int(active) and saved['closures']==2
          and support['tracked']==(ticks or [START])[-1] and saved['verified']==(not active)
          and r['support_sha256']==files[slot+'/support.npz'],'changed opportunity count')
    with np.load(folder/'support.npz',allow_pickle=False) as z:
        nodes,tcp,u,v = z['nodes'],z['tcp'],z['u'],z['v']
    check(len(nodes)==len(mon)==len(tcp),'truncated observations')
    layer = r['effective_grip']['layer_m']
    values = [signals(nodes,tcp,u,v,mon,layer,k) for k in [START,*ticks]]
    alarms = {}
    if active:
        last = mon[-1]
        deep = policy.supports(nodes[-1],last['contacts'],u,v,layer)
        check(last['health']==support['last_health'],'changed final alarm')
        for arm in ARMS:
            state = last['health'][arm]['state']
            reasons = ([state] if state!='stable' else [])+(['depth'] if len(deep[arm])<2 else [])
            if reasons:
                alarms[arm] = reasons
        check(bool(alarms),'unexplained interruption')
    return dict(timetable,values=values,end=len(mon),alarms=alarms)


def lead(row,arm,metric,period):
    # In a stationary control use both actual checks independently of the movement stride.
    stride = period if row['active'] else 1
    threshold = row['values'][0][arm]['reserve_mm']*.5 if metric=='reserve_mm' else THRESHOLD
    previous = False
    for i in range(stride,len(row['values']),stride):
        v = row['values'][i][arm][metric]
        alert = v<=threshold if metric=='reserve_mm' else v>=threshold
        if previous and alert:
            return row['end']-row['ticks'][i-1]
        previous = alert
    return None


def compare(rows,metric,period):
    hits,other,controls = {},[],[]
    for k,row in rows.items():
        for arm in ARMS:
            gap = lead(row,arm,metric,period)
            if gap is not None:
                if arm in row['alarms']:
                    check(gap>0,'warning came too late')
                    hits[k+'/'+arm] = gap
                else:
                    (other if row['active'] else controls).append(k+'/'+arm)
    return dict(lead_ticks=hits,other_side=other,stationary=controls)


def summarize(rows):
    check(list(rows)==[n+'/'+s for n in PINS for s in SLOTS],'incomplete rehearsal population')
    valid = {}
    for name in PINS:
        saved = read(HOME/name/'recovery/scores.json')
        for slot in SLOTS:
            key = name+'/'+slot
            r,s = rows[key],saved[slot]
            check(bool(r)==(s['recovery']['movement'] is not None),'changed eligibility')
            if not r:
                continue
            expected = schedule(dict(checkpoint=dict(steps=START),complete=s['verified'],
                observed=['recovery_'+str(i) for i in range(len(s['recovery']['shots']))],
                **{k:v for k,v in s['recovery'].items() if k in ('events','increments')}))
            check(expected=={k:r[k] for k in expected} and len(r['values'])==len(r['ticks'])+1
                  and r['end']==s['support']['steps']==(r['ticks'] or [START])[-1]+int(r['active'])
                  and bool(r['alarms'])==r['active'] and all(
                  set(pair)==set(ARMS) and all(v['deep']>=2 and v['reserve_mm']>0.
                  and np.isfinite([v['patch_mm'],v['drift_mm'],v['reserve_mm']]).all()
                  for v in pair.values()) for pair in r['values']),'changed support evidence')
            valid[key] = r
    active = {k:r for k,r in valid.items() if r['active']}
    stats = {metric:{str(p):compare(valid,metric,p) for p in PERIODS}
             for metric in ('patch_mm','drift_mm','reserve_mm')}
    return dict(slots=len(rows),started=len(valid),stationary=len(valid)-len(active),active=len(active),
                alarm_sides=sum(len(r['alarms']) for r in active.values()),
                opportunities={k:len(r['ticks']) for k,r in active.items()},
                active_images=sum(r['observed'] for r in active.values()),stats=stats,
                visual_evidence=False,authority=False,qualification=False,new_cuts=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and lock(OUT)==read(OUT/'lock.json')
          and read(OUT/'start.json')==plan(),'unsealed schedule')
    data = read(OUT/'predictions.json')
    rows = {}
    for name in PINS:
        saved = read(HOME/name/'recovery/scores.json')
        for s in SLOTS:
            key = name+'/'+s
            rows[key] = assess(key,data[key],saved[s])
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report['opportunities'],sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected schedule seal')
        score(sys.argv[2])
