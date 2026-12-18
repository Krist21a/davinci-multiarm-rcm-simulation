"""Audit same-exposure slit range. Seal optical decisions before reading any PBD coordinates."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import phase4_current_surface as optical
import phase4_blade_span as a
import phase4_chain_replay as replay
from run_phase4_visual_resume_v3 import ROOT,HOME,DATA,SLOTS,first,read,sha,emit,check

ID = 'phase4_current_surface_v1'
OUT = DATA/ID
STUDIES = ["phase4_visual_chain_v7",
           "phase4_visual_chain_v8",
           "phase4_visual_chain_v9",
           "phase4_visual_chain_v10",
           "phase4_visual_resume_v2",
           "phase4_visual_resume_v3"]
PINS = (
    'd1891d6525343185571a29b827208e19c65825b1fc56643bedb7345e86fa87b9',
    'f8691ec352ee6cfade0b756494fc6194f8beaf1e23de077802ff1368a1bb9ff5',
    '446792272789ffcb1eba664cdfcc55c091d55a8360616e40e4b27d6c2c192a39',
    '9f4b3f0c49b123122b4c2087a2d44b98018c80f8326e77a268ba5399907b8cc8',
    'df5df799dc5e3e5e0ea4a1e0c586ac844531c45aaf2ee43232abe0df52a257bb',
    'b4b3b19b1d7ccad5d00f1eff61f6df58b4727a2f791cd251a3314db1975b263b')
SHIFT = (0.,.15,.25,.35)
METHODS = ('raw','surface','interval')
KEYS = a.tags(3)[:4]


def registration():
    for name,pin in zip(STUDIES,PINS,strict=True):
        root = HOME/name
        folder = root/('resume' if 'resume' in name else 'chain')
        report = read(folder/'summary.json')
        check(sha(folder/'summary.json')==pin and sha(folder/'scores.json')==report['scores']
              and sha(root/'lock.json')==report['physical'],'changed reference study')
    scripts = [Path(m.__file__) for m in (optical,optical.window,optical.window.work,
               optical.window.work.chart,a,a.path,a.adjustment,a.live,replay)]
    return dict(id=ID,studies=STUDIES,pins=list(PINS),slots=SLOTS,modes=list(METHODS),shift_mm=list(SHIFT),
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in [Path(__file__),*scripts]},
        comparison='fa12be100762c38c04bac089543be2372b085475438a0dd0111fc9465d08d1cc',
        design='Use all 24 retired development attempts, V7/8 separately from V9/10 and resume V2/3. '
               'Each fourth closed positioning with four consumed, timed near observations is eligible. '
               'Recompute each of the last two from its native RGB-D packet only. Keep measured tip, '
               'lateral datum, orientations, original raw clearances, consistency and target checks. '
               'Replace only axial range with a same-image face-plane estimate at the visible lip. '
               'Compare the point and an interval also requiring both ends at two spatial standard '
               'errors. This interval is not a statistical safety guarantee. Missing readings refuse. '
               'Shift both the front and target in each of the final two observations toward the '
               'stationary tool by 0.15, 0.25 and 0.35 mm, including the full shift in both new '
               'measurements. Numerical perturbations only. Seal all outcomes before reading support. '
               'Require recovery of both bias cases, no lost passes, no noncompliant pass including '
               'shifts, and lower mean and worst axial errors on each group. No motion or Q credit.')


def load_slot(study,slot):
    folder = DATA/study/slot
    files = read(HOME/study/'lock.json')
    check(sha(folder/'run.json')==files[slot+'/run.json']
          and sha(folder.parent/'registration.json')==files['registration.json'],'changed optical source')
    d = read(folder/'run.json')
    station = read(folder.parent/'registration.json')['station']
    return folder,files,d,station


def test_cases(obs,measures,model,start,end,ref,axes):
    cases = []
    for shift in SHIFT:
        views = [dict(o,front=o['front']-.001*shift*o['v'],target=o['target']-.001*shift*o['v'])
                 for o in obs[2:]]
        all_views = obs[:2]+views
        eligible = all(a.distance(o['target'],x['target'])<=.40 for o in all_views for x in all_views)
        eligible &= all(a.distance(o['target'],end[:,3])<=.40 and (end[:,3]-start[:,3])@o['v']>0.
                        for o in views)
        votes = dict.fromkeys(METHODS,bool(eligible))
        for o,measurement in zip(views,measures,strict=True):
            seen = start.copy()
            seen[:,3] = o['tip']
            def verified(front):
                return all(a.path.clearance(model,pose,o['front'],o['v'])>=.40 and
                    a.path.clearance(model,pose,front,o['v'])>=.40 and
                    all(a.adjustment.orientation(dict(axes=frame),front,model,pose,end)['ok']
                        for frame in (ref['axes'],axes)) for pose in (seen,start))
            votes['raw'] &= verified(o['front'])
            if 'error' in measurement:
                votes['interval'] = votes['surface'] = False
                continue
            adjusted = o['front']+.001*measurement['delta_mm']*o['v']
            width = .002*measurement['sigma_mm']*o['v']
            votes['surface'] &= verified(adjusted)
            votes['interval'] &= votes['surface'] and all(verified(f) for f in (adjusted-width,adjusted+width))
        cases.append(dict(shift=shift,**{k:bool(v) for k,v in votes.items()}))
    return cases


def predict_one(study,slot,model,constants):
    folder,files,d,station = load_slot(study,slot)
    cycle = d['cycles'].get('3',{})
    if 'near' not in cycle or not all(d.get(k,{}).get('consumed') for k in KEYS):
        return {}
    plan = cycle['approach']
    rows = [d[k] for k in KEYS]
    frames = [cycle['images'][k] for k in KEYS]
    obs = [o for i in (0,2) for o in a.path.pair(frames[i:i+2],rows[i:i+2],station,model,'near')]
    ref = a.adjustment.reference.reference(d['observations']['settled'],station)
    axes,_ = a.live.estimate(plan,obs,ref)
    check(d['fourth']['accepted'] and d['fourth']['verdict']['closures']==3
          and len(set(o['digest'] for o in obs))==4 and all(o['prefix']==7 for o in obs)
          and all(row['shutter']['sensor']==ref['sensor']==plan['sensor']
                  and row['shutter']['serial']==plan['serial']+1+i
                  and row['steps']==plan['steps']+(15,16,31,32)[i]
                  and cycle['hold'][KEYS[i]]['timing']['functional'] for i,row in enumerate(rows)),
          'unverified position')
    choice = cycle['near']['candidates'][-1]
    start,end = [model.pose(np.array(choice[key])) for key in ('start_q','hypothetical_q')]
    measured = []
    for key,o in zip(KEYS[2:],obs[2:],strict=True):
        with patch.dict(replay.old.host.packet.VIEWS,work=optical.window.VIEW):
            arrays = replay.old.frame(folder,key,files[slot+'/'+key+'.npz'])
        for arr in arrays:
            arr.flags.writeable = False
        check(replay.old.optics.fingerprint(arrays)==o['digest']
              and np.allclose(o['q'],choice['start_q'],rtol=0.,atol=1.e-6),'stale frame')
        try:
            value = optical.observe(arrays,constants)
        except (ValueError,np.linalg.LinAlgError) as exc:
            value = dict(error=str(exc))
        else:
            R,t = np.array(station['cam_R']),np.array(station['cam_t'])
            for key_m,point in (('tip_m',o['tip']),('raw_m',o['front']),
                                ('front_m',o['front']+.001*value['delta_mm']*o['v'])):
                check(a.distance(R@value[key_m]+t,point)<1.e-6,'calibration mismatch')
        measured.append(dict(value,digest=o['digest'],key=key))
    return dict(shots=measured,tests=test_cases(obs,measured,model,start,end,ref,axes))


def predict():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    model,constants = first.reach.constants()[0],first.archive.constants()
    cases = {s+'/'+k:predict_one(s,k,model,constants) for s in STUDIES for k in SLOTS}
    check(plan==registration(),'changed comparison')
    emit(OUT/'predictions.json',cases)
    emit(OUT/'lock.json',replay.lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(study,slot,pred,model,previous):
    check(bool(pred)==previous['available'],'changed availability')
    if not pred:
        return {}
    folder,files,d,station = load_slot(study,slot)
    support = folder/'support.npz'
    check(sha(support)==files[slot+'/support.npz'],'unsealed geometry')
    with np.load(support,allow_pickle=False) as z:
        xyz,u,v = z['nodes'],z['u'],z['v']
    R,t = np.array(station['cam_R']),np.array(station['cam_t'])
    end = model.pose(np.array(d['cycles']['3']['near']['candidates'][-1]['hypothetical_q']))
    poses,shots = [],[]
    for key,item in zip(KEYS[2:],pred['shots'],strict=True):
        row = d[key]
        check(item['key']==key and item['digest']==row['digest'],'wrong exposure')
        mid = xyz[row['steps']-1,7,11:13].mean(0)
        pose = model.pose(np.array(row['q']))
        poses.append((pose,mid))
        shot = dict(key=key,digest=item['digest'],actual_mm=float(1000.*((mid-pose[:,3])@v)))
        raw = a.path.observe(d['cycles']['3']['images'][key],row,station,model,'near')
        shot.update(raw_error_mm=float(1000.*((raw['front']-mid)@v)),
                    raw_gap_mm=float(1000.*((raw['front']-raw['tip'])@v)))
        if 'error' in item:
            shot.update(error=item['error'])
        else:
            est = R@item['front_m']+t
            shot.update(surface_error_mm=float(1000.*((est-mid)@v)),sigma_mm=item['sigma_mm'],
                        gap_mm=float(1000.*((est-raw['tip'])@v)),rays=item['rays'])
        shots.append(shot)
    tests = []
    for case,control in zip(pred['tests'],previous['tests'],strict=True):
        ok = all(a.adjustment.orientation(dict(axes=[u,v]),front-.001*case['shift']*v,
                                          model,pose,end)['ok'] for pose,front in poses)
        check(all(case[k]==control[k] for k in ('shift','raw')) and ok==control['valid'],
              'original comparison did not reproduce')
        tests.append(dict(case,valid=bool(ok),paired=control['paired']))
    return dict(shots=shots,tests=tests)


def summarize(rows):
    check(list(rows)==[s+'/'+k for s in STUDIES for k in SLOTS],'missing development slot')
    digests = set()
    for data in rows.values():
        if not data:
            continue
        check([s['key'] for s in data['shots']]==list(KEYS[2:])
              and [t['shift'] for t in data['tests']]==list(SHIFT),'missing exposure or stress')
        for shot in data['shots']:
            check(shot['digest'] not in digests and len(shot['digest'])==64,'reused frame')
            digests.add(shot['digest'])
        for test in data['tests']:
            check(all(type(test[k]) is bool for k in (*METHODS,'valid','paired'))
                  and (not test['interval'] or test['surface'])
                  and (not test['surface'] or all('error' not in s for s in data['shots'])),
                  'unsupported decision')
    stats = {}
    for label,group in (('earlier',STUDIES[:2]),('prior',STUDIES[2:])):
        items = [v for k,v in rows.items() if v and k.split('/')[0] in group]
        nominal = [v['tests'][0] for v in items]
        bad = [t for v in items for t in v['tests'][1:] if not t['valid']]
        shots = [s for v in items for s in v['shots']]
        def error(key):
            values = [abs(s[key]) for s in shots if key in s]
            return [float(np.mean(values)),max(values)] if values else None
        def count(method):
            return dict(accepted=sum(t[method] for t in nominal),
                lost=sum(t['raw'] and not t[method] for t in nominal),
                invalid=sum(t[method] and not t['valid'] for t in nominal),
                false_accepts=sum(t[method] for t in bad),added=sum(t[method] and not t['raw'] for t in bad))
        stats[label] = dict(eligible=len(items),frames=len(shots),outside=len(bad),
             unreadable=sum('error' in s for s in shots),raw_mm=error('raw_error_mm'),
             surface_mm=error('surface_error_mm'),counts={m:count(m) for m in (*METHODS,'paired')})
    check([(s['eligible'],s['outside']) for s in stats.values()]==[(6,17),(13,34)],
          'changed challenge set')
    bias = [rows[STUDIES[-1]+'/'+name]['tests'][0] for name in SLOTS[1:3]]
    def passes(method):
        return all(t[method] for t in bias) and all(not s['unreadable'] and all(
             x<y for x,y in zip(s['surface_mm'],s['raw_mm'],strict=True)) and not any(
             s['counts'][method][k] for k in ('invalid','lost','false_accepts')) for s in stats.values())
    winners = [m for m in METHODS[1:] if passes(m)]
    return dict(slots=len(rows),groups=stats,bias={m:sum(t[m] for t in bias) for m in METHODS},
                passed=bool(winners),eligible_methods=winners,authority=False,qualification=False,new_cuts=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==replay.lock(OUT)
          and read(OUT/'start.json')==registration(),'changed predictions')
    path = DATA/'phase4_diagnostic_isolated_v1/transfer.json'
    check(sha(path)==registration()['comparison'],'changed comparison')
    previous = read(path)['cases']
    model = first.reach.constants()[0]
    rows = {key:grade(*key.split('/'),v,model,previous[key])
            for key,v in read(OUT/'predictions.json').items()}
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
