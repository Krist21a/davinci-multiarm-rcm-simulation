"""Native PBD only. Contrast holding with spending a smaller, positive final allowance."""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_partial_burst as portion
import phase4_contact_checkpoint as lab
import run_phase4_optical_bursts_v3 as live
from phase4_uneven_response_audit import ERR
from phase4_optical_bursts_audit import HOME,ROOT,DATA,SLOTS,read,sha,emit,check,lock,spans

ID = 'phase4_partial_burst_v1'
OUT = DATA/ID
PIN = '959218ab49038b84a3dc3c87d72cab39d2f1795417c7c8eed49daecc00adc6fb'
MODES = {'hold':[0,0],**ERR}
TIMES = (465,478,479)


def plan():
    check(sha(live.SPEC)==live.PIN==PIN and lab.INDEX==352,'changed protocol')
    files = [Path(__file__),live.SPEC,live.AUDITOR,lab.LUA,*(Path(m.__file__) for m in (
             live,portion,portion.dual,portion.fixed,lab,lab.policy,lab.specimen)),
             *(ROOT/'scripts/analysis'/f for f in ('phase4_uneven_response_audit.py',
             'phase4_optical_bursts_audit.py','phase4_pull_cadence.py')),
             ROOT/'scripts/task/phase4_recovery_hold.py']
    return dict(id=ID,spec=PIN,errors_um=MODES,ticks=list(TIMES),physics=lab.PHYSICS,
                inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                authority=False,qualification=False,independent_trials=0,
                design='Retrospective after seeing the first positive but short request in V3. '
                'Freeze all four selections before grading. In the shadow allocation require two '
                'full matched optical grants followed by a new direct and dual positive request '
                'shorter than the equal final reserve. Compare hold with spending only this allowance '
                'over six protected pairs. No extrapolated fourth grant, no render, no optical claim. '
                'Restart native PBD at 353, reproduce nodes, contacts and slips through 465, hold '
                'after two ticks per pair, score 478 and 479. Stress endpoint readbacks by +/-10 um '
                'per side, distributed across the six increments. Require actual inward evidence on '
                'all three spans at 465, no alarms, no overstretch or dispersion after the move, '
                'and a reduced maximum absolute span error at both times in every matched comparison '
                'before any further observation study. Separately count all-three normal pairs.')


def register(pin):
    check(pin==PIN and not (live.REPORT/'lock.json').exists(),'late protocol')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan())
    print('seal',sha(OUT/'start.json'),flush=True)


def verify():
    check(plan()==read(OUT/'start.json') and read(live.REPORT/'lock.json')==lock(live.REPORT)
          and read(live.REPORT/'start.json')['spec']==PIN,'different optical input')
    return sha(live.REPORT/'lock.json')


def proposals(raw):
    check(list(raw)==list(SLOTS),'incomplete slots')
    out = {}
    for n,r in raw.items():
        offer = None
        if r and len(r['gates'])>=3:
            first,second,g = r['gates'][:3]
            previous = [e['decision'] for e in (first,second)]
            check(all(v['allowed'] and v['reason']=='pull' for v in previous)
                  and g['key']=='recovery_3' and g['view']['images']==r['images'][:3]+r['images'][9:11],
                  'changed prefix')
            offer = portion.offer(r['allocation']['estimate'],[v['verdict'] for v in previous],
                                  g['view'],g['decision']['verdict'])
            if offer:
                check(not g['decision']['allowed'] and r['end']==g['decision']['reason']=='exceeds_request'
                      and r['bursts']==2 and len(r['gates'])==3,'wrong comparison')
        out[n] = dict(end=r['end'] if r else None,offer=offer)
    return out


def predict(pin):
    check(verify()==pin and not (live.REPORT/'scores.json').exists(),'late selection')
    selected = proposals(read(live.REPORT/'predictions.json'))
    check(verify()==pin and not (live.REPORT/'scores.json').exists(),'unblinded optical selection')
    emit(OUT/'predictions.json',dict(witness=pin,selected=selected))
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def trajectory(world,offer,mode):
    check(len(world.tcp)==465 and mode in MODES and not offer['authority'],'wrong start')
    tail = np.repeat(world.tcp[-1:],14,axis=0)
    if mode!='hold':
        total = np.zeros(2)
        for i,m in enumerate(offer['steps_m']):
            delta = m+np.asarray(MODES[mode])*1.e-6/6.
            check((delta>0.).all() and (delta<=.00005).all(),'readback outside step bounds')
            total += delta
            tail[i*2:,:,:,3] = world.tcp[-1,:,:,3]+np.outer(total*[-1.,1.],world.u)
        check(np.allclose(total,offer['requested_m']+np.asarray(MODES[mode])*1.e-6,
                          rtol=0.,atol=1.e-15),'wrong readback total')
    check(np.array_equal(tail[-3],tail[-1]),'moving observation')
    return np.concatenate((world.tcp[353:],tail))


def simulate(w,offer,mode):
    frames = {}
    worst = drift = 0.
    retained = deep = 336
    for item,x in w.simulate(trajectory(w,offer,mode)):
        t = 353+item['step']
        if t<=465:
            ref = w.record['monitor'][t-1]
            worst = max(worst,float(1000.*np.max(np.linalg.norm(x-w.x[t-1],axis=2))))
            check(not item['alarms'] and worst<1.e-6 and all(
                  sorted(item[a]['active'])==sorted(c['node'] for c in ref['contacts'][a])
                  and item[a]['retained']==sorted(ref['health'][a]['retained'])
                  and abs(item[a]['drift_mm']-ref['health'][a]['drift_mm'])<1.e-6 for a in lab.ARMS),
                  'unmatched material prefix')
        for a in lab.ARMS:
            drift = max(drift,item[a]['drift_mm'])
            deep = min(deep,item[a]['deep'])
            retained = min(retained,len(item[a]['retained']))
        if t in TIMES:
            frames[str(t)] = spans(w.x[143],x)
    return dict(frames=frames,end=t,alarms=item['alarms'],max_slip_mm=drift,min_deep=deep,
                min_kept=retained,prefix_error_mm=worst)


def summarize(selected,rows,source):
    check(list(selected)==list(rows)==list(source)==list(SLOTS),'missing trajectory')
    valid = sum(v['verified'] for v in source.values())
    chosen = passed = normal = alarms = 0
    for n,p in selected.items():
        row = rows[n]
        if not p['offer']:
            check(row is None,'unrequested motion')
            continue
        chosen += 1
        check(list(row)==list(MODES) and source[n]['verified'] and source[n]['steps']==465
              and source[n]['observation']['end']==p['end']=='exceeds_request','different selection')
        ref = source[n]['spans']['465']
        support = all(x['action']=='would_pull' for x in ref.values())
        def maximum(r,t):
            return max(abs(v['mm']) for v in r['frames'][t].values())
        for mode,z in row.items():
            frames = z['frames']
            check(z['prefix_error_mm']<1.e-6 and all(x['action']==ref[k]['action'] and
                  abs(x['mm']-ref[k]['mm'])<1.e-6 for k,x in frames['465'].items())
                  and list(frames)==[str(t) for t in TIMES if t<=z['end']],'invalid baseline')
            if z['alarms']:
                alarms += 1
                continue
            check(z['end']==479 and z['max_slip_mm']<.15 and z['min_deep']>=2 and z['min_kept']>=3,
                  'unreported alarm')
            if mode=='hold' or row['hold']['alarms']:
                continue
            labels = [x['action'] for t in ('478','479') for x in frames[t].values()]
            normal += int(all(a=='in_band' for a in labels))
            passed += int(support and all(a in ('in_band','would_pull') for a in labels)
                          and all(maximum(z,t)<maximum(row['hold'],t) for t in ('478','479')))
    return dict(verified=valid,selected=chosen,alternatives=chosen*len(ERR),improved=passed,alarms=alarms,
                normal=normal,screen=valid==4 and chosen>0 and not alarms and passed==chosen*len(ERR),
                authority=False,qualification=False,independent_trials=0)


def score(pin):
    raw = read(OUT/'predictions.json')
    p = HOME/live.ID/'audit'
    s = read(p/'summary.json')
    source = read(p/'scores.json')
    def validate():
        check(pin==sha(OUT/'lock.json') and read(OUT/'lock.json')==lock(OUT)
              and verify()==s['lock']==raw['witness']
              and sha(p/'summary.json')==sha(live.REPORT/'summary.json')
              and s['scores']==sha(p/'scores.json')==sha(live.REPORT/'scores.json')
              and raw['selected']==proposals({n:x['observation'] for n,x in source.items()})
              and not (OUT/'scores.json').exists(),'different records')
    validate()
    runtime = lab.LuaRuntime()
    rows = {}
    for n,r in raw['selected'].items():
        rows[n] = None
        if r['offer']:
            w = lab.Replay(live.ID+'/'+n,runtime)
            rows[n] = {m:simulate(w,r['offer'],m) for m in MODES}
            print(n,'replayed',flush=True)
    result = summarize(raw['selected'],rows,source)
    validate()
    emit(OUT/'scores.json',dict(raw,rows=rows))
    emit(OUT/'summary.json',dict(result,verification=sha(p/'summary.json'),lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    operations = {'--register':register,'--predict':predict,'--score':score}
    check(len(sys.argv)==3 and sys.argv[1] in operations,'expected seal')
    operations[sys.argv[1]](sys.argv[2])
