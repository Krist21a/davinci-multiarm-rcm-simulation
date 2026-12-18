"""Estimate the scale of third-stroke centring before staged exposures, without authorizing a cut."""
from contextlib import chdir
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import phase4_third_shared_replay as prior
import phase4_chain_centring as centre
from phase4_third_shared_replay import (ROOT,HOME,DATA,TRIALS,SLOTS,KEYS,first,load_slot,read,sha,emit,
                                        lock,check,joint,old,OFFSETS)
from phase4_chain_centring import path,distance,geo

ID = 'phase4_third_center_preview_v1'
OUT = DATA/ID
PIN = '88d53dc09e72ed859d19542710c046329913e7604d61c9abff82867058ca8d9a'
BASE = HOME/prior.ID


def plan():
    check(sha(BASE/'summary.json')==PIN and read(BASE/'start.json')==prior.plan()
          and sha(BASE/'scores.json')==read(BASE/'summary.json')['scores']
          and sha(BASE/'lock.json')==read(BASE/'summary.json')['lock'],'changed uncentred study')
    files = [Path(__file__),Path(centre.__file__),Path(path.__file__),Path(path.stage.kinematics.__file__),
             BASE/'summary.json',BASE/'lock.json',BASE/'scores.json']
    return dict(id=ID,uncentred=PIN,trials=TRIALS,slots=SLOTS,offsets_mm=list(OFFSETS),
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='The near hypothetical endpoint precedes optical centring. In 18 of 26 earlier '
               'actual third closures that preliminary endpoint would have failed frozen replay. '
               'Preview the existing registered 0.30 times 7 centring rule with the same optical '
               'pitch, start and tool orientation, using only the transverse consensus of the two '
               'parked and two approach images instead of a future six-image basis. Include all '
               '40 attempts from the prior study and only its sealed bisector arm. Apply original '
               'travel and near target checks. Require no loss of proposals, intact starts, valid '
               'alignment, exact nominal seven-row native sweeps and positive room on every '
               'available state. Report signed lateral perturbations separately. Do not invent '
               'later exposures or treat this preview as the staged decision. No change to control.')


def preview(candidate,axis,pitch,obs,model,limits):
    q,end = [np.array(candidate[k]) for k in ('start_q','hypothetical_q')]
    a,b = model.pose(q),model.pose(end)
    arm = .5*(6.5*pitch-.10)
    delta = candidate['shift_mm']*(1.-.30*7./arm)
    check(0.<delta<.30,'unexpected blade offset')
    target = b[:,3]-.001*delta*axis
    step = target-a[:,3]
    length = np.linalg.norm(step)
    shortened = max(0.,length-.001998)
    target -= shortened*step/length
    final = path.stage.kinematics.solve(model,limits,q,target,b[:,0],b[:,2])
    pose = model.pose(final)
    travel = distance(a[:,3],pose[:,3])
    check(shortened<=.00005 and distance(target,pose[:,3])<=.01
          and distance(pose[:,3],b[:,3])<=.30 and .2<=travel<=2.
          and all(geo.in_limits(j,limits,3.) for j in np.linspace(q,final,16)),'changed travel')
    for o in obs:
        check((pose[:,3]-a[:,3])@o['v']>0. and (pose[:,3]-b[:,3])@o['v']<=2.e-6 and
              distance(pose[:,3],o['target'])<=.40 and joint.current.adjustment.orientation(
              dict(axes=[o['u'],o['v']]),o['front'],model,a,pose)['ok'],'changed near heading or aim')
    return dict(candidate,hypothetical_q=final.tolist(),travel_mm=travel,target_m=target.tolist(),
                shift_mm=float(candidate['shift_mm']-delta),reduction_mm=float(delta))


def predict_one(key,earlier,model,limits):
    if not earlier:
        return {}
    base = earlier['bisector']
    if 'error' in base:
        return dict(preview=base)
    folder,files,d,station = load_slot(*key.split('/'))
    cycle = d['cycles']['2']
    frames = [cycle['images'][k] for k in KEYS]
    obs = path.pair(frames,[d[k] for k in KEYS],station,model,'near')
    check(base['candidate']['sources'][1:]==[o['digest'] for o in obs],'changed optical pair')
    view = cycle['approach']['views']+list(obs)
    axis = joint.current.control.consensus(view)[0]
    pitch = np.mean([f['result']['landmark']['pitch_mm'] for f in frames])
    try:
        cur = preview(base['candidate'],axis,pitch,obs,model,limits)
    except ValueError as exc:
        return dict(preview=dict(error=str(exc)))
    return dict(preview=dict(base,candidate=cur))


def predict():
    info = plan()
    check(read(BASE/'lock.json')==lock(prior.OUT),'different predictions')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    old_plans = read(prior.OUT/'predictions.json')
    model,limits,_ = first.reach.constants()
    proposals = {k:predict_one(k,item,model,limits) for k,item in old_plans.items()}
    check(info==plan(),'changed registration')
    emit(OUT/'predictions.json',proposals)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def summarize(rows):
    baseline = read(BASE/'scores.json')
    check(list(rows)==list(baseline),'changed attempts')
    tests = []
    lost = 0
    for key,item in rows.items():
        check(bool(item)==bool(baseline[key]),'missing pair')
        if not item:
            continue
        prior_plan = baseline[key]['bisector']
        if 'error' in prior_plan:
            check(item['error']==prior_plan['error'],'bypassed veto')
        elif 'error' in item:
            lost += 1
        else:
            check(item['intact']==prior_plan['intact'] and item['basis']==prior_plan['basis']
                  and item['step']==prior_plan['step']==375 and .2<=item['travel_mm']<=2.
                  and [t['offset_mm'] for t in item['tests']]==list(OFFSETS)
                  and all(t['exact']==(t['lost']==14 and t['prefix']==t['farthest']==t['partial']==7
                  and not t['off_centre']) for t in item['tests']) and item['passed']==bool(
                  item['intact'] and item['aligned'] and item['room_mm']>0. and item['tests'][0]['exact']),
                  'changed native check')
            tests.append(item)
    done = sum(t['passed'] for t in tests)
    displaced = [sum(t['tests'][i]['exact'] for t in tests) for i in (1,2)]
    return dict(slots=len(rows),ready=len(tests),lost=lost,exact=done,displaced=displaced,
        no_guide=rows[TRIALS[-1]+'/'+SLOTS[-1]]['passed'],passed=done==len(tests)>0 and not lost,
        new_cuts=0,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed preview')
    rows = {}
    runtime,model = old.stage.native.LuaRuntime(),first.reach.constants()[0]
    with chdir(OUT):
        for key,item in read(OUT/'predictions.json').items():
            if not item:
                rows[key] = {}
                continue
            folder,files,_,_ = load_slot(*key.split('/'))
            check(all(sha(folder/k)==files[folder.name+'/'+k] for k in
                      ('result.json','support.npz','uncut.json','final.json')),'changed physical evidence')
            rows[key] = prior.assess(folder,item,runtime,model)['preview']
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(sys.argv[2])
