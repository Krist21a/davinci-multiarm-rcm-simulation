"""Replay only the paired optical prescriptions against identical prehistory and original PBD."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_tooth_flow_audit as vision
import phase4_uneven_attribution as control
from phase4_uneven_attribution import (ROOT,HOME,DATA,read,sha,emit,check,lock,parent,trial,lab,ref,
                                      run,transfer,TIMES,DELAY,GATES,EXPECTED,action,passed,METHOD)

ID = 'phase4_tooth_response_v1'
OUT = DATA/ID
PIN = 'fccb085ae9038bfedd03160a9a8557c26d124b21223c69ad060fa809c5cbab01'
MODES = ('wide','native')


def plan(pin):
    base = control.plan()
    d = HOME/vision.ID
    s = read(d/'summary.json')
    check(sha(d/'summary.json')==pin==PIN==sha(vision.OUT/'summary.json') and
          sha(d/'scores.json')==s['scores']==sha(vision.OUT/'scores.json') and
          sha(d/'lock.json')==s['lock']==sha(vision.OUT/'lock.json') and
          lock(vision.OUT)==read(d/'lock.json') and read(d/'start.json')==vision.plan(vision.PIN),
          'unverified native estimates')
    paths = [Path(__file__),Path(vision.__file__),Path(vision.eye.__file__)]
    return dict(id=ID,vision=pin,control=control.PIN,cases=base['cases'],modes=list(MODES),
                errors_um=parent.ERR,gates=list(GATES),authority=False,qualification=False,independent_trials=0,
                inputs={**base['inputs'],**{x.relative_to(ROOT).as_posix():sha(x) for x in paths}},
                design='Compare the same 33 paired movements from an identical real 415-step prefix. '
                'Substitute only the two supported native left texture estimates. Keep original '
                'direction checks, travel cap, right estimate and reserve, contact policy, timing '
                'and blade. Replay all five endpoint settings for every available pair. Reproduce '
                'all old profiles exactly. Record contact, before, after, exact edges and joint '
                'pass separately. No new images of changed material, no reuse of later image '
                'approvals, no new approach or third bite authorized.')


def proposals():
    a = read(parent.OUT/'predictions.json')['rows']
    b = read(vision.OUT/'predictions.json')
    out = {}
    for n in trial.SLOTS:
        v = b['plans'][n]
        pair = [r['observation'] for r in b['records'] if r['slot']==n and r['group']==trial.ID]
        check(a[n]['prediction']==v['original'] and a[n]['plan']==parent.reader.forecast(v['original'])
              and vision.eye.substitute(v['original'],pair)==v['proposal'],'changed image displacement')
        out[n] = dict(wide=a[n]['plan'],native=v['proposal'])
    return out


def predict(pin):
    cfg = plan(pin)
    raw = proposals()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',raw)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def simulate(cfg,plans,archive):
    model = run.first.reach.constants()[0]
    runtime = lab.LuaRuntime()
    rows = {}
    for n,g in cfg['cases'].items():
        w = lab.Replay(trial.ID+'/'+n,runtime)
        old = lab.Replay(g+'/'+n,runtime)
        check(ref.initial(old,n)==archive[n]['origin'] and parent.prefix(w,old)==archive[n]['error_mm'],
              'different physical origin')
        blade = ref.blade(old,g,n,model,DELAY)
        row = rows[n] = {}
        for m,p in plans[n].items():
            row[m] = {}
            if p is None:
                continue
            for err in parent.ERR:
                steps = parent.sequence(p,METHOD,err)
                path = parent.trajectory(w,steps)
                check(np.array_equal(path[:62],w.tcp[353:]),'changed disturbance')
                with (patch.object(transfer,'trajectory',return_value=path),
                      patch.object(ref,'blade',return_value=blade)):
                    raw = ref.simulate(w,g,n,model,steps,METHOD)
                with patch.multiple(transfer,TIMES=TIMES,DELAY=DELAY):
                    result = dict(transfer.grade(METHOD,raw),travel_mm=np.array(steps)[:,1:].sum(0).tolist())
                if m=='wide':
                    check(result==archive[n]['profiles'][METHOD][err],'different control trajectory')
                row[m][err] = result
            print(n,m,flush=True)
    return rows


def summarize(rows,plans,archive):
    check(list(rows)==list(plans)==list(trial.SLOTS),'incorrect cases')
    for n,row in rows.items():
        check(list(row)==list(plans[n])==list(MODES) and plans[n]['wide']==archive[n]['plan'] and
              row['wide']==archive[n]['profiles'][METHOD],'incorrect reference')
        for m,p in plans[n].items():
            check(list(row[m])==([] if p is None else list(parent.ERR)),'missing corner')
            if p is None:
                continue
            check(p['mm'][1]==plans[n]['wide']['mm'][1] and p['authority'] is False and
                  p['moves'][METHOD]==[p['mm'][0],p['mm'][1]-.1],'modified reserve')
            for key,x in row[m].items():
                t = x['end']
                check(415<t<=587 and list(x['frames'])==[str(i) for i in GATES if i<=t]
                      and x['travel_mm']==np.array(parent.sequence(p,METHOD,key))[:,1:].sum(0).tolist()
                      and x['exact']==(x['direct']==4 and x['dead']==EXPECTED)
                      and x['before']==transfer.earlier.normal(x['frames'],GATES[:-2])
                      and x['after']==transfer.earlier.normal(x['frames'],GATES[-2:])
                      and (x['alarms'] or t==587 and x['min_kept']>=3 and x['min_deep']>=2
                           and x['max_slip_mm']<.15),'inconsistent result')
                for frame in x['frames'].values():
                    check(list(frame)==['left','right','full'] and all(
                        np.isfinite([z['mm'],z['mad']]).all() and action(z['mm'],z['mad'])==z['action']
                        for z in frame.values()),'changed span')
    result = {}
    for m in MODES:
        group = [x for y in rows.values() for x in y[m].values()]
        nominal = [y[m]['nominal'] for y in rows.values() if y[m]]
        result[m] = dict(available=len(group),nominal=sum(map(passed,nominal)),
                         corners=sum(map(passed,group))-sum(map(passed,nominal)),
                         before=sum(x['before'] for x in group),after=sum(x['after'] for x in group),
                         exact=sum(x['exact'] for x in group),alarms=sum(bool(x['alarms']) for x in group),
                         max_slip_mm=max((x['max_slip_mm'] for x in group),default=None))
    return dict(results=result,authority=False,qualification=False,independent_trials=0)


def score(pin):
    cfg = plan(PIN)
    plans = proposals()
    check(sha(OUT/'lock.json')==pin and lock(OUT)==read(OUT/'lock.json') and cfg==read(OUT/'start.json')
          and plans==read(OUT/'predictions.json') and not (OUT/'scores.json').exists(),'unsealed response')
    archive = read(HOME/parent.ID/'scores.json')
    rows = simulate(cfg,plans,archive)
    result = summarize(rows,plans,archive)
    check(cfg==plan(PIN) and lock(OUT)==read(OUT/'lock.json'),'changed evidence')
    emit(OUT/'scores.json',dict(plans=plans,rows=rows))
    emit(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'supply vision or plan seal')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
