"""Stationarity veto and a common-offset negative control. Never shift an estimate with a prior view."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import phase4_fourth_precision as prior
from phase4_fourth_precision import (ROOT,HOME,DATA,read,sha,check,emit,lock,KEYS,first,TRIALS,SLOTS,SHIFT,
                                REFUSAL,load_slot,replay,sensor,a,permits,camera,CAL)
import phase4_stationary_lip as material

ID = 'phase4_fourth_stationary_v1'
OUT = DATA/ID
SOURCE = HOME/prior.ID
PIN = '8b6ee744e221d006734d62381636ece5c05176f640727a6b009815f274ffba64'
TESTS = ('local','common')
VETOES = {f'{v}_{k}':(v,k) for v in ('face','precision','joint') for k in (2,3)}
MODES = ('original','precision',*VETOES)


def plan():
    s = read(SOURCE/'summary.json')
    check(sha(SOURCE/'summary.json')==PIN and s['scores']==sha(SOURCE/'scores.json')
          and s['lock']==sha(SOURCE/'lock.json') and read(SOURCE/'start.json')==prior.plan()
          and not s['eligible'],'different precision study')
    paths = [Path(__file__),Path(material.__file__),SOURCE/'summary.json',SOURCE/'scores.json',
             Path(a.path.stage.__file__)]
    return dict(id=ID,parent=PIN,modes=list(MODES),offsets=list(SHIFT),tests=list(TESTS),
        sources={**prior.plan()['sources'],**{p.relative_to(ROOT).as_posix():sha(p) for p in paths}},
        design='Retrospective following five incorrect shifted approvals with inverse-variance '
               'weighting. Do not change the optical readings, combine positions across shutters '
               'for action, or fit thresholds. Use two before and two after measurements solely '
               'to veto inconsistent material motion at two and three propagated standard errors. '
               'Check face, joint range and their intersection. Same 49 actual plans. Score all '
               'original post-move shifts, and a negative control moving ALL four observations '
               'and geometry equally, holding the command fixed. Recheck the original pre-move '
               'closed path and target under common perturbation. This is not a replanned action '
               'or an optical rendering. A uniform bias cannot be detected by differencing. Seal '
               'all decisions before geometry. Require V15 recovery, no nominal losses or invalid '
               'accept in either test, no missing reading. No new authority or qualification.')


def decision(original,precision,drift):
    result = dict(original=original,precision=precision)
    for key,(which,limit) in VETOES.items():
        modes = ('face','precision') if which=='joint' else (which,)
        result[key] = bool(precision and drift and all(drift[k]['ratio']<=limit for k in modes))
    return result


def travel(views,model,limits,q,end):
    try:
        a.path.common_start(views,model,limits,q,.40)
        check(all(a.distance(x['target'],end[:,3])<=.40 for x in views),'shifted pre-move target')
        return True
    except ValueError:
        return False


def trial(name,slot,model,limits,constants,bias):
    folder,files,d,station = load_slot(name,slot)
    cycle = d.get('cycles',{}).get('3',{})
    if 'near' not in cycle or not all(d.get(k,{}).get('consumed') for k in KEYS):
        return {}
    rows,frames = [d[k] for k in KEYS],[cycle['images'][k] for k in KEYS]
    obs = [o for i in (0,2) for o in a.path.pair(frames[i:i+2],rows[i:i+2],station,model,'near')]
    ref = a.adjustment.reference.reference(d['observations']['settled'],station)
    axes,_ = a.live.estimate(cycle['approach'],obs,ref)
    command = cycle['near']['candidates'][-1]
    q = np.asarray(command['start_q'])
    start,end = model.pose(q),model.pose(np.array(command['hypothetical_q']))
    shots,measured = [],[]
    for k,f,o in zip(KEYS,frames,obs,strict=True):
        with patch.dict(replay.old.host.packet.VIEWS,work=camera.window.VIEW):
            packet = replay.old.frame(folder,k,files[slot+'/'+k+'.npz'])
        for arr in packet:
            arr.flags.writeable = False
        result = sensor.sensor.observe(packet,constants)
        check(o['digest']==replay.old.optics.fingerprint(packet) and f['result']['chart']==result['chart']
              and f['result'].get('surface',result['surface'])==result['surface']
              and cycle['hold'][k]['timing']['functional'],'changed optical evidence')
        m = sensor.measurement(dict(f,result=dict(f['result'],surface=result['surface'])),o,station)
        measured.append(m)
        try:
            x = camera.measure(packet,result['chart'],m,bias)
        except (ValueError,IndexError,np.linalg.LinAlgError):
            x = None
        shots.append(dict(digest=o['digest'],key=k,value=x,face_mm=m['delta_mm']))
    complete = all(x['value'] for x in shots)
    check(all(x['value'] for x in shots[2:]),'missing scored precision')
    values = [x['value']['correction_mm'] for x in shots[2:]]
    tests = []
    for shift in SHIFT:
        pair = dict(shift=shift)
        for label in TESTS:
            views,stationary = [],[]
            for j,(o,s) in enumerate(zip(obs,shots,strict=True)):
                move = .001*(shift if label=='common' or j>=2 else 0.)*o['v']
                front = o['front']-move
                views.append(dict(o,front=front,target=o['target']-move))
                if complete:
                    x = s['value']
                    stationary.append(dict(digest=o['digest'],prefix=o['prefix'],
                        face=front+.001*s['face_mm']*o['v'],face_sigma_mm=x['face_sigma_mm'],
                        precision=front+.001*x['correction_mm']*o['v'],precision_sigma_mm=x['sigma_mm']))
            drift = material.consistency(stationary,axes[1]) if complete else None
            pre = label=='local' or travel(views[:2],model,limits,q,end)
            def vote(deltas):
                return pre and permits(views,measured[2:],deltas,model,start,end,ref,axes)
            pair[label] = dict(pre=pre,drift=drift,**decision(vote(None),vote(values),drift))
        tests.append(pair)
    return dict(shots=shots,tests=tests)


def predict():
    info = plan()
    model,limits = first.reach.constants()[:2]
    constants = first.archive.constants()
    bias = read(CAL/'fit.json')['groups']['4_staged']['offset_mm'][2]
    rows = {}
    for name in TRIALS:
        for slot in SLOTS:
            rows[name+'/'+slot] = trial(name,slot,model,limits,constants,bias)
        print(name,sum(map(bool,rows.values())),flush=True)
    check(info==plan(),'changed design')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(key,record,model):
    if not record:
        return {}
    name,slot = key.split('/')
    folder,files,d,_ = load_slot(name,slot)
    support = folder/'support.npz'
    check(sha(support)==files[slot+'/support.npz'],'different scoring data')
    with np.load(support,allow_pickle=False) as z:
        xyz,u,v = z['nodes'],z['u'],z['v']
    end = model.pose(np.asarray(d['cycles']['3']['near']['candidates'][-1]['hypothetical_q']))
    poses = [(xyz[d[k]['steps']-1,7,11:13].mean(0),model.pose(np.asarray(d[k]['q']))) for k in KEYS[2:]]
    tests = [dict(test,valid=bool(all(a.adjustment.orientation(dict(axes=[u,v]),
             mid-.001*test['shift']*v,model,pose,end)['ok'] for mid,pose in poses))) for test in record['tests']]
    return dict(shots=record['shots'],tests=tests)


def summarize(rows):
    controls = read(SOURCE/'scores.json')
    check(list(rows)==list(controls),'missing slot')
    available = []
    ids = set()
    for key,row in rows.items():
        prev = controls[key]
        check(bool(row)==bool(prev),'missing exposure')
        if not row:
            continue
        shots = row['shots']
        check([s['key'] for s in shots]==list(KEYS) and
              all(x['value']==y['value'] and x['digest']==y['digest'] and x['face_mm']==y['face_mm']
                  for x,y in zip(shots[2:],prev['shots'],strict=True)),'changed measurement')
        ids.update(s['digest'] for s in shots)
        for test,old in zip(row['tests'],prev['tests'],strict=True):
            check(all(test[k]==old[k] for k in ('shift','valid')) and
                  all(test['local'][k]==old[k] for k in ('original','precision')),'different controls')
            for k in TESTS:
                r = test[k]
                drift = r['drift']
                check(bool(drift)==all(s['value'] is not None for s in shots) and
                      (not drift or (set(drift)=={'face','precision'} and all(
                      x['sigma_mm']>0. and x['ratio']==abs(x['drift_mm'])/x['sigma_mm']
                      for x in drift.values()))) and (r['pre'] or not (r['precision'] or r['original']))
                      and {m:r[m] for m in MODES}==decision(r['original'],r['precision'],drift),
                      'inconsistent veto')
            if not test['shift']:
                check(test['local']==test['common'],'changed nominal')
        available.append(row)
    check(len(available)==49 and len(ids)==196,'missing pair')
    nominal = [row['tests'][0]['local'] for row in available]
    outside = [t for row in available for t in row['tests'] if not t['valid']]
    check(len(outside)==243,'different challenges')
    refusal = rows[REFUSAL]['tests'][0]['local']
    def stats(mode):
        return dict(accepted=sum(t[mode] for t in nominal),lost=sum(t['original'] and not t[mode] for t in nominal),
                    recovered=refusal[mode],**{k:sum(t[k][mode] for t in outside) for k in TESTS})
    modes = {m:stats(m) for m in MODES}
    missing = sum(not t['drift'] for t in nominal)
    winners = [k for k in VETOES if modes[k]['recovered'] and not missing
               and not any(modes[k][m] for m in ('lost',*TESTS))]
    return dict(slots=len(rows),pairs=len(available),missing=missing,outside=len(outside),methods=modes,
                eligible=winners,authority=False,qualification=False,new_cuts=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'different lock')
    model = first.reach.constants()[0]
    rows = {k:grade(k,v,model) for k,v in read(OUT/'predictions.json').items()}
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(sys.argv[2])
