"""Replay a framing-only optical controller. Freeze its requests before projecting encoder truth."""
from pathlib import Path
import sys

import numpy as np

import phase4_field_landmarks as previous
from phase4_field_landmarks import replay,camera,read,sha,check,emit,SLOTS,ROOT,CALIBRATION
import phase4_field_contour as eye
import run_phase4_field_probe_v3 as exp

ID = 'phase4_field_contour_v1'
OUT = exp.DATA/ID
BASE = exp.HOME/previous.ID
SOURCE = '0d2bba8be1d67ee47d297a1b1c3f05655b44a225b42d6288ed3fdb0bd2b79f48'


def registration():
    report = read(BASE/'summary.json')
    start = read(BASE/'start.json')
    check(sha(BASE/'summary.json')==SOURCE and sha(BASE/'observations.json')==report['observations']
          and sha(BASE/'start.json')==report['start'] and sha(exp.OUT/'lock.json')==start['physical']
          and sha(exp.HOME/exp.ID/'field/summary.json')==start['report']
          and sha(exp.OUT/'registration.json')==sha(exp.HOME/exp.ID/'registration.json')
          and all(sha(ROOT/k)==v for k,v in start['sources'].items()),'different source')
    sources = [Path(__file__),Path(eye.__file__),Path(exp.__file__),Path(exp.live.__file__)]
    return dict(id=ID,source=SOURCE,physical=start['physical'],batch=sha(exp.OUT/'registration.json'),
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in sources},
                design='Known development images. Frame 0 must be clear. Only frame 1 can request a '
                       'view change. Frame 2 is diagnostic. Score against projected closed tip and pivot '
                       'after sealing. Report 2 mm framing consistency separately from enclosure. '
                       'No actuator, 3D confirmation, qualification or cutting authority.')


def projection_context(data,key):
    row = data[key]
    at = camera.feedback.Exposure(**dict(row['instant'],ecm=tuple(row['instant']['ecm'])))
    R,t = camera.check_proof(row['before'],at,data['third']['render_targets']['wide'])
    return at.ecm,R,t


def suggest(rig,reference,current,frames,context):
    try:
        check(len(frames)==2 and all(x['blade'] for x in frames)
              and not reference['objects'],'missing unambiguous reference or current contour')
        return eye.request(rig,reference,current,frames[1]['blade'],*context)
    except ValueError as exc:
        return dict(status='HOLD',reason=str(exc))


def predict():
    plan = registration()
    files = read(exp.OUT/'lock.json')
    recorded = read(BASE/'observations.json')
    rig, = [x for x in read(CALIBRATION) if x['arm']=='ecm']
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    rows = {}
    for name in SLOTS:
        folder = exp.OUT/name
        check(sha(folder/'run.json')==files[name+'/run.json'],'changed capture')
        data = read(folder/'run.json')
        frames = []
        proposal = dict(status='HOLD')
        for i,key in enumerate(replay.KEYS):
            pixels = replay.load(folder,files,key)
            obs = recorded[name]['frames'][i]
            check(obs['image']==i and obs['digest']==camera.optics.fingerprint(pixels)==data[key]['digest'],
                  'different optical sample')
            view = obs['view']
            context = projection_context(data,key)
            try:
                frame = dict(blade=eye.contour(pixels,view))
            except ValueError as exc:
                frame = dict(blade=None,reason=str(exc))
            frames.append(dict(frame,digest=obs['digest']))
            if i==1:
                proposal = suggest(rig,recorded[name]['frames'][0]['view'],view,frames,context)
        rows[name] = dict(frames=frames,first=proposal)
    check(plan==registration(),'source changed during replay')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',replay.lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def assess(blade,tip,pivot,R,t):
    if blade is None:
        return dict(found=False,inside=False,consistent=False)
    points = (np.asarray([tip,pivot])-t)@R
    check(np.all(points[:,2]>0.),'invalid closed pose')
    uv = (np.asarray(eye.SIZE)-1.)/2.-eye.FOCAL*points[:,:2]/points[:,2,None]
    lo,hi = eye.measured.check_pixels(blade['bounds'],(2,2))
    err = float(np.linalg.norm(uv[0]-blade['tip_px'])*points[0,2]/eye.FOCAL)
    return dict(found=True,inside=bool(np.all((lo<=uv)&(uv<=hi))),
                consistent=err<=eye.ALLOWANCE_M,tip_error_mm=1000.*err,projected_px=uv.tolist())


def evaluate(scenario,first,q,reference):
    expected = dict(occlusion_fixed='parallax',occlusion_moving='parallax',
                    view_bias='tracking',nominal='STATIONARY')[scenario]
    status = first['status']
    check(status in ('HOLD','REQUEST','STATIONARY'),'unexpected authority')
    if status!='REQUEST':
        return dict(scenario=scenario,status=status,matched=status==expected)
    step = eye.measured.vector(first['delta_deg'],(2,))
    check(0.<np.linalg.norm(step)<=eye.policy.MAX_STEP_DEG+1.e-9 and first['predicted_gain_px']>=1.,
          'invalid camera request')
    q = eye.measured.camera(q)
    eye.measured.camera(q+np.r_[step,0.])
    distance = q[:2]-eye.measured.camera(reference)[:2]
    before,after = float(np.linalg.norm(distance)),float(np.linalg.norm(distance+step))
    return dict(scenario=scenario,status=status,mode=first['mode'],delta_deg=first['delta_deg'],
                before_deg=before,after_deg=after,matched=first['mode']==expected
                and (expected!='tracking' or after<before))


def summarize(rows):
    check(list(rows)==list(SLOTS) and all(len(r['frames'])==3 for r in rows.values())
          and [r['scenario'] for r in rows.values()]==list(exp.live.SCENARIOS),'incomplete field scores')
    samples = [x for row in rows.values() for x in row['frames']]
    errors = [x['tip_error_mm'] for x in samples if x['found']]
    return dict(samples=len(samples),found=len(errors),enclosed=sum(x['inside'] for x in samples),
                consistent=sum(x['consistent'] for x in samples),max_error_mm=max(errors,default=None),
                requests=sum(x['status']=='REQUEST' for x in rows.values()),
                matched=sum(x['matched'] for x in rows.values()),actual_moves=0,
                active_recoveries=0,authority=False,qualification=False)


def score(pin):
    check(not (OUT/'scores.json').exists() and sha(OUT/'lock.json')==pin
          and read(OUT/'lock.json')==replay.lock(OUT) and read(OUT/'start.json')==registration(),
          'unbound or already scored')
    files = read(exp.OUT/'lock.json')
    conditions = exp.live.conditions(read(exp.OUT/'registration.json'))
    predictions = read(OUT/'predictions.json')
    model = exp.first.reach.constants()[0]
    rows = {}
    for name in SLOTS:
        path = exp.OUT/name/'run.json'
        check(sha(path)==files[name+'/run.json'],'different station')
        data = read(path)
        pose = model.pose(np.asarray(data['second_park']['q']))
        tip = pose[:,3]
        pivot = tip+pose[:,:3]@model.blade_local()[0][0]
        check(np.linalg.norm(pivot-tip)<=eye.REACH_M,'incorrect tool geometry')
        case = predictions[name]
        angles = []
        frames = []
        for frame,key in zip(case['frames'],replay.KEYS,strict=True):
            check(frame['digest']==data[key]['digest'],'incorrect exposure')
            q,R,t = projection_context(data,key)
            angles.append(q)
            frames.append(assess(frame['blade'],tip,pivot,R,t))
        result = evaluate(conditions[name].scenario,case['first'],angles[1],angles[0])
        rows[name] = dict(result,frames=frames)
    summary = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(summary,lock=pin,scores=sha(OUT/'scores.json')))
    print(summary,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --predict or --score DIGEST')
        score(sys.argv[2])
