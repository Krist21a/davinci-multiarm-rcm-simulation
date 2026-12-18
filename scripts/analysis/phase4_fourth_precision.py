"""Current aperture information vs a disjoint metal profile veto on frozen closed placements."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import phase4_fourth_wall as prior
from phase4_fourth_wall import (ROOT,HOME,DATA,read,sha,check,emit,lock,KEYS,first,TRIALS,SLOTS,SHIFT,
                                REFUSAL,load_slot,replay,sensor,a,refine,permits)
import phase4_wall_precision as camera

ID = 'phase4_fourth_precision_v1'
OUT = DATA/ID
SOURCE = HOME/prior.ID
PIN = 'bb87d31ccb0bbf5eb43bc63923a7e20b5425f55b0656f74d561915df26f0baef'
CAL = HOME/'phase4_relative_cues_v1'
MODES = ('original','profile','precision','both')
FIT = TRIALS[:3]


def plan():
    s = read(SOURCE/'summary.json')
    check(sha(SOURCE/'summary.json')==PIN and s['scores']==sha(SOURCE/'scores.json')
          and s['lock']==sha(SOURCE/'lock.json') and read(SOURCE/'start.json')==prior.plan()
          and not s['eligible'] and read(CAL/'start.json')['training']==FIT
          and sha(CAL/'fit.json')=='3a491f604ecdb5ce23f1815c8948b74a5d4f253cc26a43e3d57e0d8d22f87358',
          'different wall or blade study')
    paths = [Path(__file__),Path(camera.__file__),Path(sys.modules[camera.profile.__module__].__file__),
             CAL/'start.json',CAL/'fit.json',SOURCE/'summary.json',SOURCE/'scores.json']
    return dict(id=ID,parent=PIN,calibration=FIT,methods=list(MODES),shifts=list(SHIFT),
        sources={**prior.plan()['sources'],**{p.relative_to(ROOT).as_posix():sha(p) for p in paths}},
        design='Exploratory after native-strip results, same 72 attempts. No fitting. Keep raw '
               'clearance and original drift and target vetoes. Propagate 0.5 mm ray noise through '
               'the rotated original wall sampling pattern counting duplicate addresses, then use '
               'inverse variance weights for the current wall and same-image quadratic face. Keep '
               'the separate face veto. Cross with a veto from two disjoint blade flanks, using the '
               'existing signed gap calibration from chain 7-9. Test the full geometry with each '
               'tip separately, including original distal tip and encoder checks. No hinge input. '
               'Retain all controls, report calibration cases separately and compare shifts before '
               'accessing physical scores. Require V15 recovery, no missing or lost nominal passes, '
               'no invalid accept at any displacement, improved mean and maximum wall distance error '
               'and at least 90 percent empirical coverage within two estimated standard deviations '
               'in each partition. Scatter is not a safety guarantee. No new authority or action.')


def evaluate(obs,fields,values,model,start,end,ref,axes):
    tests = []
    for shift in SHIFT:
        views = obs[:2]+[dict(o,front=o['front']-.001*shift*o['v'],target=o['target']-.001*shift*o['v'])
                         for o in obs[2:]]
        def vote(precision,profile):
            if any(x is None or (profile and x['profile'] is None) for x in values):
                return False
            deltas = [x['correction_mm'] for x in values] if precision else None
            if not permits(views,fields,deltas,model,start,end,ref,axes):
                return False
            if not profile:
                return True
            for o,m,x in zip(views[2:],fields,values,strict=True):
                if precision:
                    o,m = refine(o,m,x['correction_mm'])
                # This estimate is already calibrated via its own same-frame gap.
                flank = dict(o,tip=o['tip']+.001*x['profile']['tip_offset_mm']*o['v'])
                try:
                    sensor.dual.confirm(flank,m,0.,model,start,end,ref,axes)
                except ValueError:
                    return False
            return True
        original = permits(views,fields,None,model,start,end,ref,axes)
        tests.append(dict(shift=shift,original=original,profile=original and vote(False,True),
                          precision=vote(True,False),both=vote(True,True)))
    return tests


def predict_one(name,slot,model,constants,bias):
    folder,files,d,station = load_slot(name,slot)
    cycle = d.get('cycles',{}).get('3',{})
    if 'near' not in cycle or not all(d.get(k,{}).get('consumed') for k in KEYS):
        return {}
    rows,frames = [d[k] for k in KEYS],[cycle['images'][k] for k in KEYS]
    obs = [o for i in (0,2) for o in a.path.pair(frames[i:i+2],rows[i:i+2],station,model,'near')]
    ref = a.adjustment.reference.reference(d['observations']['settled'],station)
    axes,_ = a.live.estimate(cycle['approach'],obs,ref)
    command = cycle['near']['candidates'][-1]
    start,end = [model.pose(np.array(command[k])) for k in ('start_q','hypothetical_q')]
    shots,fields = [],[]
    for k,f,o in zip(KEYS[2:],frames[2:],obs[2:],strict=True):
        with patch.dict(replay.old.host.packet.VIEWS,work=camera.window.VIEW):
            packet = replay.old.frame(folder,k,files[slot+'/'+k+'.npz'])
        for arr in packet:
            arr.flags.writeable = False
        result = sensor.sensor.observe(packet,constants)
        check(o['digest']==replay.old.optics.fingerprint(packet) and f['result']['chart']==result['chart']
              and f['result'].get('surface',result['surface'])==result['surface']
              and np.allclose(o['q'],command['start_q'],rtol=0.,atol=1.e-6),'changed exposure')
        m = sensor.measurement(dict(f,result=dict(f['result'],surface=result['surface'])),o,station)
        fields.append(m)
        try:
            value = camera.measure(packet,result['chart'],m,bias)
        except (ValueError,IndexError,np.linalg.LinAlgError):
            value = None
        shots.append(dict(digest=o['digest'],key=k,face_mm=m['delta_mm'],value=value,
                          change={} if not value else dict(precision=value['correction_mm'])))
    tests = evaluate(obs,fields,[s['value'] for s in shots],model,start,end,ref,axes)
    return dict(shots=shots,tests=tests)


def predict():
    info = plan()
    model,constants = first.reach.constants()[0],first.archive.constants()
    fit = read(CAL/'fit.json')
    bias = fit['groups']['4_staged']['offset_mm'][2]
    records = {}
    for name in TRIALS:
        for slot in SLOTS:
            row = predict_one(name,slot,model,constants,bias)
            records[name+'/'+slot] = row
            if row:
                check(all((s['digest'] in fit['ids'])==(name in FIT) for s in row['shots']),'fit overlap')
        print(name,sum(map(bool,records.values())),flush=True)
    check(info==plan(),'changed proposal')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    emit(OUT/'predictions.json',records)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def stats(group):
    shots = [s for v in group for s in v['shots']]
    good = [s for s in shots if s['value']]
    def metrics(method):
        err = [abs(s['errors_mm'][method]) for s in good]
        return [float(np.mean(err)),max(err)] if err else None
    def count(mode):
        nominal = [v['tests'][0] for v in group]
        outside = [t for v in group for t in v['tests'] if not t['valid']]
        return dict(accepted=sum(t[mode] for t in nominal),
                lost=sum(t['original'] and not t[mode] for t in nominal),
                unsafe=sum(t[mode] for t in outside),added=sum(t[mode] and not t['original'] for t in outside))
    return dict(pairs=len(group),shots=len(shots),readable=len(good),
                profiles=sum(s['value']['profile'] is not None for s in good),
                hidden=sum(s['value']['pivot']['state']=='foreground' for s in good),
                covered=sum(abs(s['errors_mm']['precision'])<=2.*s['value']['sigma_mm'] for s in good),
                coverage=len(good) and sum(abs(s['errors_mm']['precision'])<=2.*s['value']['sigma_mm']
                                            for s in good)/len(good),
                errors_mm={m:metrics(m) for m in ('original','precision','face')},
                counts={m:count(m) for m in MODES})


def summarize(rows):
    controls = read(SOURCE/'scores.json')
    check(list(rows)==list(controls),'missing slot')
    groups = dict(calibration=[],evaluation=[])
    for k,v in rows.items():
        r = controls[k]
        check(bool(v)==bool(r),'missing observation')
        if not v:
            continue
        for x,y in zip(v['shots'],r['shots'],strict=True):
            check(all(x[q]==y[q] for q in ('digest','key','face_mm')) and
                  all(x['errors_mm'][q]==y['errors_mm'][q] for q in ('original','face')),'different material')
            p = x['value']
            if p:
                f,w = p['face_sigma_mm'],p['wall_sigma_mm']
                check(0.<p['effective']<=p['unique']<=p['rays'] and w>0. and f>0.
                      and abs(p['gain']-w*w/(w*w+f*f))<1.e-12
                      and abs(p['sigma_mm']**2-(1./(1./w**2+1./f**2)))<1.e-12
                      and p['correction_mm']==x['change']['precision']==p['gain']*x['face_mm'],
                      'inconsistent precision')
        for t,b in zip(v['tests'],r['tests'],strict=True):
            check(all(t[q]==b[q] for q in ('shift','original','valid')) and
                  all(type(t[m]) is bool for m in MODES) and (not t['profile'] or t['original'])
                  and (not t['both'] or t['precision']),'different control or bypass')
            if any(t[m] for m in MODES[1:]):
                check(all(x['value'] and (x['value']['profile'] or not (t['profile'] or t['both']))
                      for x in v['shots']),'unsupported reading')
        groups['calibration' if k.split('/')[0] in FIT else 'evaluation'].append(v)
    g = {k:stats(v) for k,v in groups.items()}
    check([v['pairs'] for v in g.values()]==[10,39],'changed denominator')
    refusal = rows[REFUSAL]['tests'][0]
    def passed(mode):
        return refusal[mode] and all(v['shots']==v['readable'] and v['coverage']>=.90 and
            (mode=='precision' or v['profiles']==v['shots']) and not v['counts'][mode]['unsafe']
            and not v['counts'][mode]['lost'] and all(x<y for x,y in
            zip(v['errors_mm']['precision'],v['errors_mm']['original'],strict=True)) for v in g.values())
    return dict(slots=len(rows),groups=g,refusal=refusal,eligible=[m for m in MODES[1:] if passed(m)],
                authority=False,qualification=False,new_cuts=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'changed optical evidence')
    model = first.reach.constants()[0]
    rows = {k:prior.grade(k,v,model) for k,v in read(OUT/'predictions.json').items()}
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
