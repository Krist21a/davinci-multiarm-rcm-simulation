"""Paired fourth-placement ablation on every retired slot. Freeze before physical comparison."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import phase4_current_surface_replay as old
from phase4_current_surface_replay import (SLOTS,HOME,ROOT,DATA,load_slot,emit,read,sha,first,KEYS,
                                           a,replay,check)
from phase4_chain_replay import lock
import phase4_resume_surface as sensor
import phase4_fourth_wall_depth as depth
from phase4_plain_read import Unreadable

ID = 'phase4_fourth_wall_v1'
OUT = DATA/ID
TRIALS = old.STUDIES+[f'phase4_visual_resume_v{i}' for i in range(4,16)]
MODES = ('original','core','wide','difference')
SHIFT = (0.,.05,.10,.15,.20,.25,.30,.35,-.05,-.10,-.15,-.20,-.25,-.30,-.35)
BASE = HOME/'phase4_current_surface_v5'
REFUSAL = TRIALS[-1]+'/'+SLOTS[-1]


def plan():
    versions = {}
    for name in TRIALS:
        root = HOME/name
        folder = root/('resume' if 'resume' in name else 'chain')
        report = read(folder/'summary.json')
        check(sha(folder/'scores.json')==report['scores'] and sha(root/'lock.json')==report['physical'],
              'changed reference study')
        versions[name] = sha(folder/'summary.json')
    check(list(versions.values())[:6]==list(old.PINS)
          and versions[TRIALS[-1]]=='defb0dcc8206d101f199c763ee20921c820102600a72990aa01b5333e3dc2c4e'
          and read(BASE/'summary.json')['scores']==sha(BASE/'scores.json'),'changed reference results')
    modules = (depth,depth.planar,depth.window,sensor,sensor.sensor,sensor.sensor.rim,sensor.sensor.surface,
               sensor.dual,sensor.dual.optical,a,a.path,a.live,a.adjustment,old,replay)
    paths = [Path(__file__),BASE/'summary.json',*(Path(m.__file__) for m in modules)]
    return dict(id=ID,studies=versions,slots=SLOTS,modes=list(MODES),shifts_mm=list(SHIFT),
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
        design='All 72 retired attempts, 19 historical pairs and subsequent V4-V15 pairs separately. '
               'Native wall widths selected after visual inspection of chain V7 and resume V15. '
               'This is retrospective, not a new blind run. Compare the rotated-grid wall with '
               'native centre and wider strips projected along the measured axis, and their '
               'difference added at the old datum. Retain existing optical calibration. Report '
               'standard error of projected rays, not a bound on total error. Preserve original '
               'raw clearance, target and pitch checks, independent curved face, metal, encoder '
               'and axes. Use fixed far edge to update pitch. No adjustment to motion or limits. '
               'Stress both post-move front and target over signed shifts at 0.05 mm spacing, '
               'translate face equally. Include all 3 historical positive challenges. Require '
               'V15 recovery, no lost nominal passes, no nominal invalid pass, zero invalid '
               'accepts on original stress grid and no additional invalid pass across denser '
               'grid, lower mean and worst absolute axial error per period and no unreadable '
               'measurements. Seal before opening support. No execution or qualification credit.')


def refine(o,m,delta):
    # Six remaining cells between this observed lip and the unchanged opposite edge.
    check(o['prefix']==7 and abs(delta)<=.40 and m['digest']==o['digest'],'unbound wall')
    pitch = o['pitch']-delta/6.
    check(.70<pitch<1.10 and abs(6.*pitch/.865-6.)<=.45,'changed observed slit')
    front = o['front']+.001*delta*o['v']
    target = front+.001*(1.5*pitch-.10)*o['v']
    return dict(o,front=front,target=target,pitch=pitch),dict(m,delta_mm=m['delta_mm']-delta)


def permits(obs,measures,values,model,start,end,ref,axes):
    try:
        views,fields = obs,measures
        if values is not None:
            check(len(values)==2 and all(a.distance(o['target'],x['target'])<=.40
                  for o in obs for x in obs),'original target drift')
            views,fields = obs[:2], []
            for o,m,delta in zip(obs[2:],measures,values,strict=True):
                raw = start.copy()
                raw[:,3] = o['tip']
                check(a.distance(o['target'],end[:,3])<=.40
                      and a.path.clearance(model,raw,o['front'],o['v'])>=.40,'original clearance or target')
                v,f = refine(o,m,delta)
                views.append(v)
                fields.append(f)
        sensor.dual.check_pair(views,fields,sensor.sensor.METAL_MM,model,start,end,ref,axes)
        return True
    except ValueError:
        return False


def predict_one(name,slot,model,constants):
    folder,files,d,station = load_slot(name,slot)
    cycle = d.get('cycles',{}).get('3',{})
    if 'near' not in cycle or not all(d.get(k,{}).get('consumed') for k in KEYS):
        return {}
    rows,frames = [d[k] for k in KEYS],[cycle['images'][k] for k in KEYS]
    obs = [o for i in (0,2) for o in a.path.pair(frames[i:i+2],rows[i:i+2],station,model,'near')]
    ref = a.adjustment.reference.reference(d['observations']['settled'],station)
    approach = cycle['approach']
    axes,_ = a.live.estimate(approach,obs,ref)
    check(d['fourth']['accepted'] and d['fourth']['verdict']['closures']==3 and
          all(row['shutter']['sensor']==ref['sensor']==approach['sensor'] and o['prefix']==7
              and row['shutter']['serial']==approach['serial']+i+1
              and row['steps']==approach['steps']+(15,16,31,32)[i]
              and cycle['hold'][KEYS[i]]['timing']['functional']
              for i,(row,o) in enumerate(zip(rows,obs,strict=True))),'unverified pair')
    command = cycle['near']['candidates'][-1]
    start,end = [model.pose(np.array(command[k])) for k in ('start_q','hypothetical_q')]
    shots,fields = [],[]
    for k,f,o in zip(KEYS[2:],frames[2:],obs[2:],strict=True):
        with patch.dict(replay.old.host.packet.VIEWS,work=depth.window.VIEW):
            packet = replay.old.frame(folder,k,files[slot+'/'+k+'.npz'])
        for arr in packet:
            arr.flags.writeable = False
        result = sensor.sensor.observe(packet,constants)
        check(o['digest']==replay.old.optics.fingerprint(packet) and f['result']['chart']==result['chart']
              and f['result'].get('surface',result['surface'])==result['surface']
              and np.allclose(o['q'],command['start_q'],rtol=0.,atol=1.e-6),'changed exposure')
        m = sensor.measurement(dict(f,result=dict(f['result'],surface=result['surface'])),o,station)
        fields.append(m)
        shot = dict(key=k,digest=o['digest'],face_mm=m['delta_mm'])
        try:
            value = depth.measure(packet,result['chart'])
            check(value['level_px']==m['level_px'] and value['edges']==m['edges'],'unmatched lip')
            shot.update(observed=value,change=depth.changes(value))
        except (Unreadable,np.linalg.LinAlgError):
            shot.update(unreadable=True)
        shots.append(shot)
    tests = []
    for shift in SHIFT:
        views = obs[:2]+[dict(o,front=o['front']-.001*shift*o['v'],target=o['target']-.001*shift*o['v'])
                         for o in obs[2:]]
        test = dict(shift=shift,original=permits(views,fields,None,model,start,end,ref,axes))
        for mode in MODES[1:]:
            test[mode] = all('change' in s for s in shots) and permits(
                views,fields,[s['change'][mode] for s in shots],model,start,end,ref,axes)
        tests.append(test)
    if name in TRIALS[6:]:
        check(tests[0]['original']==('proof' in cycle),'unreproduced decision')
    return dict(shots=shots,tests=tests)


def predict():
    info = plan()
    model,constants = first.reach.constants()[0],first.archive.constants()
    rows = {}
    for name in TRIALS:
        for slot in SLOTS:
            rows[name+'/'+slot] = predict_one(name,slot,model,constants)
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
    folder,files,d,station = load_slot(name,slot)
    support = folder/'support.npz'
    check(sha(support)==files[slot+'/support.npz'],'unsealed support')
    with np.load(support,allow_pickle=False) as z:
        xyz,u,v = z['nodes'],z['u'],z['v']
    cycle = d['cycles']['3']
    end = model.pose(np.asarray(cycle['near']['candidates'][-1]['hypothetical_q']))
    shots,poses = [],[]
    for k,item in zip(KEYS[2:],record['shots'],strict=True):
        row = d[k]
        o = a.path.observe(cycle['images'][k],row,station,model,'near')
        check(item['digest']==o['digest'] and item['key']==k,'unbound assessment')
        mid = xyz[row['steps']-1,7,11:13].mean(axis=0)
        poses.append((mid,model.pose(np.asarray(row['q']))))
        offsets = dict(original=0.,face=item['face_mm'],**item.get('change',{}))
        errors = {mode:float((1000.*(o['front']-mid)+delta*o['v'])@v) for mode,delta in offsets.items()}
        shots.append(dict(item,errors_mm=errors))
    tests = [dict(test,valid=bool(all(a.adjustment.orientation(dict(axes=[u,v]),
             mid-.001*test['shift']*v,model,pose,end)['ok'] for mid,pose in poses))) for test in record['tests']]
    return dict(shots=shots,tests=tests)


def counts(rows):
    nominal = [v['tests'][0] for v in rows]
    outside = [t for v in rows for t in v['tests'][1:] if not t['valid']]
    historical = [t for t in outside if t['shift'] in old.SHIFT]
    shots = [s for v in rows for s in v['shots']]
    def metrics(mode):
        errors = [abs(s['errors_mm'][mode]) for s in shots if mode in s['errors_mm']]
        return [float(np.mean(errors)),max(errors)] if errors else None
    def accepted(mode):
        return dict(passed=sum(t[mode] for t in nominal),lost=sum(t['original'] and not t[mode] for t in nominal),
            invalid=sum(t[mode] and not t['valid'] for t in nominal),
            historical_false=sum(t[mode] for t in historical),dense_false=sum(t[mode] for t in outside),
            added=sum(t[mode] and not t['original'] for t in outside))
    def rays(mode):
        items = [s['observed'][mode] for s in shots if 'observed' in s]
        return dict(median_rays=float(np.median([x['rays'] for x in items])),
            median_sigma_mm=float(np.median([x['sigma_mm'] for x in items])),
            within_two_sigma=sum(abs(s['errors_mm'][mode])<=2*s['observed'][mode]['sigma_mm']
                                 for s in shots if 'observed' in s)) if items else None
    return dict(pairs=len(rows),shots=len(shots),unreadable=sum('change' not in s for s in shots),
        outside=len(outside),historical_outside=len(historical),counts={m:accepted(m) for m in MODES},
        errors_mm={m:metrics(m) for m in (*MODES,'face')},rays={m:rays(m) for m in ('core','wide')})


def summarize(rows):
    check(list(rows)==[s+'/'+k for s in TRIALS for k in SLOTS],'missing slot')
    prior = read(BASE/'scores.json')
    digests = set()
    for key,r in rows.items():
        if key in prior:
            check(bool(r)==bool(prior[key]),'changed availability')
            if r:
                for ctrl in prior[key]['tests']:
                    t = r['tests'][SHIFT.index(ctrl['shift'])]
                    check(t['valid']==ctrl['valid'] and t['original']==ctrl['surface'],'different control')
        if not r:
            continue
        check([s['key'] for s in r['shots']]==list(KEYS[2:]) and
              [t['shift'] for t in r['tests']]==list(SHIFT),'missing shot or stress')
        ready = True
        for s in r['shots']:
            check(s['digest'] not in digests and len(s['digest'])==64,'duplicate exposure')
            digests.add(s['digest'])
            ready &= 'change' in s
            check(('change' in s and s['change']==depth.changes(s['observed'])
                  and set(s['errors_mm'])==set((*MODES,'face'))) or
                  ('change' not in s and s.get('unreadable') and set(s['errors_mm'])=={'original','face'}),
                  'unbound measurement')
            check(np.isfinite(list(s['errors_mm'].values())).all(),'nonfinite error')
        check(all(all(type(t[m]) is bool for m in (*MODES,'valid'))
              and (ready or not any(t[m] for m in MODES[1:])) for t in r['tests']),'unsupported pass')
    groups = {k:counts([v for n,v in rows.items() if v and (n in prior)==flag])
              for k,flag in [('historical',True),('later',False)]}
    check([g['pairs'] for g in groups.values()]==[19,30] and groups['historical']['historical_outside']==51,
          'changed denominator')
    refusal = rows[REFUSAL]['tests'][0]
    check(not refusal['original'] and refusal['valid'],'different V15 baseline')
    def passes(m):
        return refusal[m] and all(not g['unreadable'] and all(
            x<y for x,y in zip(g['errors_mm'][m],g['errors_mm']['original'],strict=True))
            and not any(g['counts'][m][k] for k in ('lost','invalid','historical_false','added'))
            for g in groups.values())
    return dict(slots=len(rows),frames=len(digests),groups=groups,refusal=refusal,
                eligible=[m for m in MODES[1:] if passes(m)],qualification=False,authority=False,new_cuts=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'changed predictions')
    model = first.reach.constants()[0]
    rows = {key:grade(key,v,model) for key,v in read(OUT/'predictions.json').items()}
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
