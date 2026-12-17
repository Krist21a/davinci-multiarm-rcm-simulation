"""Replay the first optical camera request at a guarded return. There is no actuator here."""
from contextlib import contextmanager
from pathlib import Path
import subprocess
import sys
from threading import Thread

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import phase4_view_replay as replay
from phase4_view_replay import camera,read,sha,check,emit,SLOTS
from run_stage2_s2c_closed_loop_v3_6 import Pipe

ROOT = Path(__file__).resolve().parents[2]
WORKER = ROOT/'scripts/learn/phase4_field_landmarks_worker.py'
CALIBRATION = ROOT/'config/instruments/rcm_config.json'
ID = 'phase4_field_landmarks_v1'


@contextmanager
def channel():
    pipe = Pipe(0)
    try:
        pipe.proc = subprocess.Popen([str(ROOT/'.venv-learn/Scripts/python.exe'),'-B',str(WORKER),pipe.mem.name],
                       stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='ascii',bufsize=1)
        def listen():
            try:
                for line in pipe.proc.stdout:
                    pipe.q.put(line)
            finally:
                pipe.q.put(None)
        Thread(target=listen,daemon=True).start()
        check(pipe.receive(180)==dict(ready=True),'field worker unavailable')
        def measure(i,pixels):
            check(pipe.request(dict(wake=True))==dict(awake=True),'failed wake')
            pipe.image[:],pipe.depth[:] = pixels[:2]
            result = pipe.request(dict(image=i))
            check(result['image']==i and type(result['tool']) is bool,'unbound optical observation')
            return result
        yield measure
    finally:
        pipe.close()
    check(pipe.proc.returncode==0,'optical worker failed')


def propose(rig,reference,current,q,R,t):
    """No guessing a confirmation from old tool coordinates or querying after a failed first view."""
    ref,now = reference['view'],current['view']
    if not ref or not reference['tool'] or ref['tool_uv'] is None or ref['objects']:
        return dict(status='HOLD',reason='missing clear reference')
    if not now or current['tool']!=(now['tool_uv'] is not None):
        return dict(status='HOLD',reason='missing current view')
    policy = camera.feedback
    try:
        anchor = policy.check_view(ref)
        offsets = policy.check_pixels(ref['tool_uv'],(4,2))-anchor
        policy.check_view(now)
        q = policy.camera(q)
        clearance = policy.view.clearance(now,offsets)
        step,_ = policy.view.steer(now,offsets,anchor,q,R,t,policy.FOCAL,rig)
        if step is None:
            check(current['tool'] and (clearance is None or clearance>=policy.view.CLEARANCE_PX),
                  'no verified current tool or clearance')
            return dict(status='CONFIRM',clearance_px=clearance)
        delta = policy.vector(step['delta_deg'],(2,))
        check(0.<np.linalg.norm(delta)<=policy.view.MAX_STEP_DEG+1.e-9,'invalid step')
        policy.camera(q+np.r_[delta,0.])
        return dict(status='REQUEST',clearance_px=clearance,step=step)
    except ValueError as exc:
        return dict(status='HOLD',reason=str(exc))


def summarize(rows):
    check(list(rows)==list(SLOTS),'missing field observations')
    samples = [a for item in rows.values() for a in item['frames']]
    check(all(0<=len(item['frames'])<=3 and [x['image'] for x in item['frames']]==list(range(
          len(item['frames']))) for item in rows.values()),'unbound views')
    for item in rows.values():
        answer = item['first']
        frames = item['frames']
        check(answer['status'] in ('HOLD','CONFIRM','REQUEST')
              and (answer['status']=='HOLD' or len(frames)>=2 and frames[0]['tool']
              and frames[0]['view'] and frames[1]['view'] and (frames[1]['tool'] or answer['status']=='REQUEST')),
              'unverified camera proposal')
        if answer['status']=='REQUEST':
            delta = camera.feedback.vector(answer['step']['delta_deg'],(2,))
            check(0.<np.linalg.norm(delta)<=camera.feedback.view.MAX_STEP_DEG+1.e-9,'unsafe camera step')
    return dict(samples=len(samples),visible=sum(s['tool'] for s in samples),
                views=sum(bool(s['view']) for s in samples),
                usable=sum(bool(s['view'] and s['tool']) for s in samples),
                timely_200_ms=sum(camera.assess(True,s['ms'])['timely_200_ms'] for s in samples),
                requests=sum(r['first']['status']=='REQUEST' for r in rows.values()),
                confirmed=sum(r['first']['status']=='CONFIRM' for r in rows.values()),
                actual_moves=0,active_recoveries=0,authority=False,qualification=False)


def run(exp,pin):
    path = exp.HOME/exp.ID/'field'
    report = read(path/'summary.json')
    check(sha(path/'summary.json')==pin and sha(path/'scores.json')==report['scores']
          and sha(exp.OUT/'lock.json')==report['physical'] and report['observations']>0,'different source')
    files = read(exp.OUT/'lock.json')
    sources = [Path(__file__),WORKER,CALIBRATION,Path(camera.__file__),Path(replay.__file__),
               Path(camera.feedback.__file__),Path(camera.feedback.view.__file__),
               ROOT/'scripts/vision/s2c_markerless_view_v1.py',ROOT/'scripts/learn/s2c_online_perception_v3_6.py']
    rig, = [item for item in read(CALIBRATION) if item['arm']=='ecm']
    out = exp.DATA/ID
    check(not out.exists(),'duplicate field read')
    plan = dict(id=ID,source=exp.ID,report=pin,physical=report['physical'],
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in sources},
                design='Use only sealed optical inputs with the original deployment and camera calibration. '
                       'Frame zero is the closed-slit reference. Estimate all images in order. Only the first '
                       'post-stimulus observation can propose a camera change. The final recorded frame was taken '
                       'without feedback and cannot demonstrate recovery. Report the 200 ms reader comparison separately.')
    rows = {}
    with channel() as measure:
        for name in SLOTS:
            folder = exp.OUT/name
            check(sha(folder/'run.json')==files[name+'/run.json'],'changed view receipt')
            data = read(folder/'run.json')
            keys = data.get('field',{}).get('frames',[])
            check(keys==list(replay.KEYS[:len(keys)]),'wrong acquisition order')
            frames = []
            result = rows[name] = dict(frames=frames,first=dict(status='HOLD',reason='missing field'))
            for i,key in enumerate(keys):
                row = data[key]
                frameset = replay.load(folder,files,key)
                check(camera.optics.fingerprint(frameset)==row['digest'],'different image')
                at = camera.feedback.Exposure(**dict(row['instant'],ecm=tuple(row['instant']['ecm'])))
                R,t = camera.check_proof(row['before'],at,data['third']['render_targets']['wide'])
                value = measure(i,frameset)
                frames.append(dict(value,digest=row['digest']))
                if i==1:
                    result['first'] = propose(rig,frames[0],frames[1],at.ecm,R,t)
    summary = summarize(rows)
    check(summary['samples']==report['observations'] and all(sha(ROOT/k)==v for k,v in plan['sources'].items()),
          'different field sample or code')
    out.mkdir(exist_ok=False)
    emit(out/'start.json',plan)
    emit(out/'observations.json',rows)
    emit(out/'summary.json',dict(summary,start=sha(out/'start.json'),observations=sha(out/'observations.json')))
    print(summary,flush=True)
    print('seal',sha(out/'summary.json'),flush=True)


if __name__=='__main__':
    import run_phase4_field_probe_v3 as experiment
    check(len(sys.argv)==2,'provide the field summary digest')
    run(experiment,sys.argv[1])
