"""Test a bounded same-frame blade fit across entire retired continuation cohorts."""
from pathlib import Path
from unittest.mock import patch
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import phase4_open_polish as sensor
import phase4_open_pool_fit as optical
import phase4_second_session as session
import run_phase4_visual_resume_v10 as exp
from phase4_current_surface_replay import load_slot
from phase4_chain_replay import lock
from run_phase4_visual_resume_v10 import HOME,DATA,ROOT,SLOTS,read,sha,emit,check,first

ID = 'phase4_open_polish_v2'
OUT = DATA/ID
TRIALS = ['phase4_visual_resume_v'+str(i) for i in range(2,11)]
SEED = 71820
REPEATS = 16


def plan():
    paths = [Path(m.__file__) for m in (sensor,sensor.base,sensor.station,sensor.station.blade,
              optical,session,exp,sys.modules[load_slot.__module__],sys.modules[exp.arrival.__module__])]
    paths.extend((Path(__file__),sensor.base.PROFILE,sensor.station.PROFILE))
    for name in TRIALS:
        folder = HOME/name
        report = read(folder/'resume/summary.json')
        check(sha(folder/'lock.json')==report['physical'] and sha(folder/'resume/scores.json')==report['scores']
              and report['slots']==4 and not report['qualification'],'changed development cohort')
        paths.extend([folder/'resume/summary.json',folder/'resume/scores.json',folder/'lock.json'])
    return dict(id=ID,trials=TRIALS,slots=SLOTS,noise_seed=SEED,repeats=REPEATS,
        interrupted='92f536088803351e0977033178f5faee6bc2d8567c973b71b087780968d72108',
        correction='Use the single calibration tuple expected by the open worker. V1 stopped '
                   'before the first image. No change to inputs or assessment.',
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
        design='Diagnostic after the V10 refusal. Include every available first opening and first '
               'arrival in resume V2-V10, retain absent slots, do not combine different shutters. '
               'Run the isolated worker on the original pixels. Only extend a failed six-step '
               'station fit with admissible residuals at an open arrival. Reproduce those six '
               'steps, then require non-increasing weighted error, two consecutive sub-micron '
               'updates below 1e-6 mm, same profile uniqueness, material and opening checks. No '
               'changes to old admissible estimates, previous wall failures or opening targets. '
               'Challenge the numerical solver alone on 16 independent zero-mean row noise draws '
               'per arrival, sigma 0.5 mm divided by square root of the native blade pixel count. '
               'Counts are conditional stress tests on existing noisy sections, not new shots. '
               'Require recovery of the observed V10 refusal within 0.05 mm with the original '
               'closure guards, no altered earlier valid readings, and no newly recovered '
               'synthetic estimate at error >=0.05 mm. Keep time separate. No cutting or release.')


def stress(inputs,initial,rng,calibration):
    blade = sensor.station.blade
    images = tuple(sensor.window.Window(a) for a in inputs)
    rows = blade.sections(*images,blade.datum(*images,36))
    out = []
    for _ in range(REPEATS):
        perturbed = rows.copy()
        perturbed[:,3] += rng.normal(0.,.5/np.sqrt(rows[:,4]))
        report = dict(updates_mm=[])
        tip,route = None,'missing'
        try:
            tip,_ = sensor.FIT(calibration,perturbed,initial,report,blade.project)
            route = 'original'
        except (ValueError,ArithmeticError,np.linalg.LinAlgError):
            rms = report.get('rms',[])
            if len(rms)==3 and max(rms[:2])<.60 and rms[2]<.22 and len(report['updates_mm'])==6:
                try:
                    tip,_ = sensor.refine(calibration,perturbed,initial,dict(updates_mm=[]),blade.project,report)
                    route = 'continued'
                except (ValueError,ArithmeticError,np.linalg.LinAlgError):
                    pass
        out.append(dict(route=route,tip=tip))
    return out


def predict():
    info = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    rng = np.random.default_rng(SEED)
    results = {}
    model = first.reach.constants()[0]
    calibration = sensor.station.calibration()
    with sensor.channel(first.archive.constants()) as eye:
        for study in TRIALS:
            for slot in SLOTS:
                _,files,d,station = load_slot(study,slot)
                record = results[study+'/'+slot] = {}
                for role in ('open','advanced'):
                    name = slot+'/'+role+'.npz'
                    if name not in files:
                        check(role not in d,'missing source')
                        continue
                    row = d[role]
                    old = row['call']['result']
                    data = optical.image(study+'/'+slot+'/'+role,files[name])
                    eye.reset()
                    call = eye.read(data)
                    cur = call['result']
                    check(optical.archive.optics.fingerprint(data)==old['digest']==cur['digest']==row['digest']
                          and old['bound'] and cur['bound'],'unbound input')
                    changed = cur!=old
                    if changed:
                        check(role=='advanced' and sensor.eligible(old) and cur['arrival']
                              and cur['profiles']['station']['continued'] and not row['consumed'],
                              'different valid reading')
                    sample = record[role] = dict(pin=files[name],digest=row['digest'],changed=changed,
                        old=old.get('observed',False),reason=old.get('failed_at'),tip=cur.get('tip_m'),
                        seen=cur.get('observed',False),ms=call['ms'],stress=[])
                    if role!='advanced':
                        continue
                    if cur.get('rough_m') is not None:
                        sample['stress'] = stress(data,cur['rough_m'],rng,calibration)
                    if changed:
                        sample['profile'] = cur['profiles']['station']
                        ticket = d['opening']['ticket']
                        try:
                            with patch.object(exp.gate,'valid',session.functional):
                                proof = exp.arrival(dict(row,call=call),d['open'],station,model,
                                                    ticket['review']+ticket['exposures'])
                        except ValueError as exc:
                            sample['refusal'] = str(exc)
                        else:
                            sample['proof'] = proof
    check(info==plan(),'changed sources')
    emit(OUT/'predictions.json',results)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(key,s):
    point = optical.reference(key,s['pin'])
    def error(tip):
        if tip is None:
            return None
        value = float(np.linalg.norm(np.array(tip)*1000.-point))
        check(np.isfinite(value),'nonfinite distance')
        return value
    return dict(s,tip_mm=error(s['tip']),stress=[dict(route=v['route'],mm=error(v['tip'])) for v in s['stress']])


def summarize(rows):
    check(list(rows)==[s+'/'+slot for s in TRIALS for slot in SLOTS],'missing attempt')
    all_items = [v for r in rows.values() for v in r.values()]
    check(len({v['digest'] for v in all_items})==len(all_items) and
          all(list(r) in ([],['open'],['open','advanced']) for r in rows.values()),'different image set')
    advanced = [v['advanced'] for v in rows.values() if 'advanced' in v]
    changed = [s for s in all_items if s['changed']]
    for s in all_items:
        check(s['ms']>0 and (not s['old'] or not s['changed'] and s['seen'])
              and (not s['changed'] or s['reason']=='blade' and s['seen']
                   and s['profile']['continued'] and 8<=len(s['profile']['updates_mm'])<=12
                   and max(s['profile']['updates_mm'])<=.25 and s['profile']['last_step_mm']<1.e-6),
              'unsafe substitution')
    check(all(len(v['stress'])==REPEATS for v in advanced),'missing solver challenge')
    sim = [x for v in advanced for x in v['stress']]
    check(all(r['route'] in ('missing','original','continued') and (r['mm'] is None)==(r['route']=='missing')
              for r in sim),'invalid stress result')
    test = {}
    for route in ('original','continued'):
        values = [r['mm'] for r in sim if r['route']==route]
        test[route] = dict(n=len(values),worst_mm=max(values,default=None),failed=sum(e>=.05 for e in values))
    target = rows[TRIALS[-1]+'/'+SLOTS[1]]['advanced']
    recovered = sum('proof' in s and s['tip_mm']<.05 for s in changed)
    passed = (target['changed'] and len(changed)==recovered and test['continued']['failed']==0
              and all(not v['changed'] for r in rows.values() for k,v in r.items() if k=='open'))
    return dict(slots=len(rows),frames=len(all_items),arrivals=len(advanced),unchanged=len(all_items)-len(changed),
                extended=len(changed),recovered=recovered,stress=len(sim),test=test,
                timely_200_ms=sum(s['ms']<=200. for s in all_items),passed=passed,
                authority=False,qualification=False,new_cuts=0)


def score(pin):
    check(read(OUT/'lock.json')==lock(OUT) and sha(OUT/'lock.json')==pin
          and read(OUT/'start.json')==plan(),'unsealed optics')
    rows = {k:{role:grade(k+'/'+role,s) for role,s in data.items()}
            for k,data in read(OUT/'predictions.json').items()}
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected optical seal')
        score(sys.argv[2])
