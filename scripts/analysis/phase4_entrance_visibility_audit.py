"""Transfer the frozen wall reader to all archived third closures in four registered cohorts."""
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch
import sys

import numpy as np

import phase4_slit_entrance_audit as previous
from phase4_slit_entrance_audit import (read,sha,emit,check,lock,ROOT,HOME,DATA,SLOTS,images,
                                          eye,replay,source)
import phase4_entrance_visibility as moving

ID = 'phase4_entrance_visibility_v1'
OUT = DATA/ID
PIN = 'cc8003509dda18f62d3a2776fdfce4b6e0b37f4a06b127ef82dc2c6e83400625'
CONTROL = ('phase4_split_recovery_v1','phase4_relax_exchange_v1')
NORMAL = 'phase4_visual_resume_v16'
RECOVERY = 'phase4_rim_return_v1'
COHORTS = {CONTROL[0]:'68c0a8acfdf1b66763aacb0cc12046125705d93bbe7d6b8d58367b6daa4912d8',
           CONTROL[1]:'9739d67e4c428486544e7a755965760a065cba7f706bf6364532c0476f3c23ea',
           NORMAL:'51d3d98b42f9056a2dd7f3c2ee90c7fbe03385f040a5d6c3cb4238e0d1677818',
           RECOVERY:'5a1d96911d6075d0dad216b81623fc2e89e5cadca7d74967caf4d397f3f01f34'}
SEQUENCE = ('near','confirm','stage','settled','open','arrival')
STAGES = ('park_a','park_b',*SEQUENCE)
OFFSETS = (0,1,16,17,32,33,36,51)


def plan(pin):
    a = HOME/previous.ID
    check(pin==PIN==sha(a/'summary.json')==sha(previous.OUT/'summary.json')
          and sha(a/'lock.json')==sha(previous.OUT/'lock.json') and read(a/'lock.json')==lock(previous.OUT)
          and read(a/'start.json')==previous.plan(previous.PIN),'changed entrance reader')
    cases = {}
    for g,digest in COHORTS.items():
        path = 'resume' if g==NORMAL else 'recovery'
        p = HOME/g
        metadata = read(p/path/'summary.json')
        check(sha(p/path/'summary.json')==digest==sha(DATA/g/path/'summary.json')
              and sha(p/'lock.json')==metadata['physical']==sha(DATA/g/'lock.json')
              and sha(p/'registration.json')==read(p/'lock.json')['registration.json'],'changed capture')
        files = read(p/'lock.json')
        cases[g] = [n for n in SLOTS if n+'/third_arrival.npz' in files]
    check([len(v) for v in cases.values()]==[2,2,4,2],'unexpected inventory')
    paths = [Path(__file__),*(Path(m.__file__) for m in (eye,previous,images,moving))]
    return dict(id=ID,inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
                archive=pin,cohorts=COHORTS,cases=cases,stages=list(STAGES),offsets=list(OFFSETS),
                authority=False,qualification=False,independent_trials=0,
                design='Evaluate the two stationary views and all six subsequent native WORK views '
                'before actual third closures. Keep each earlier stop explicitly excluded. Separate '
                'the four prior nominal trajectories from the archived V16 and symmetric recovery '
                'transfers. They are not new trials. Use the last parked chart as an image search '
                'window with a fixed optical basis. Re-measure all wall profiles and depths in the '
                'current image. Reject occlusion, missing walls and conflicting samples. Do not reuse '
                'old 3D points. Project the recorded blade at arrival only. No negative examples of '
                'actual third-cut damage are implied.')


def observe(g,n):
    p = DATA/g/n
    files = read(HOME/g/'lock.json')
    check(sha(p/'run.json')==files[n+'/run.json'],'altered camera record')
    d = read(p/'run.json')
    station = read(HOME/g/'registration.json')['station']
    guard = d['third']['guards'][-1]
    check(guard['pose']==[3,0,.08] and all(np.allclose(guard['actual'][k],station[k],rtol=0.,atol=1.e-7)
          for k in ('cam_R','cam_t')),'camera not returned')
    first,second = d['resume']['images'].keys()
    tags = [first,second,*('third_'+k for k in SEQUENCE)]
    records = {**d['resume']['images'],**d['cycles']['2']['images']}
    anchor = records[second]['result']
    begin = d[first]
    ids = set()
    rows = {}
    for i,(stage,key,offset) in enumerate(zip(STAGES,tags,OFFSETS,strict=True)):
        row = d[key]
        shutter = row['shutter']
        result = records[key]['result']
        expected = .5 if i>=6 else 0.
        lens = row['lens'] if 'lens' in row else d['resume']['lenses'][i]
        fmt = lens['during'] if i<2 else shutter['during']
        check(row['consumed'] and row['steps']==begin['steps']+offset and row['digest'] not in ids
              and row['stamp']==shutter['stamp'] and abs(row['stamp']-begin['stamp']-.05*offset)<1.e-7
              and shutter['sensor']==d['third']['sensor']==begin['shutter']['sensor']
              and shutter['serial']==(begin['shutter']['serial']+i if i<2 else 19+i)
              and fmt['height']==1088 and fmt['width']==1152 and abs(fmt['angle']-replay.old.window.ANGLE)<1.e-9
              and lens['final']==lens['initial'] and row['jaws']==[expected,expected]
              and result['jaw']==('open' if expected else 'closed') and row['digest']==result['digest'],
              'stale optical receipt')
        pixels = images.frame(p,files,d,key)
        ids.add(row['digest'])
        start = perf_counter_ns()
        visual = eye.observe(pixels,result) if i<2 else moving.current(pixels,anchor,result)
        ms = (perf_counter_ns()-start)*1.e-6
        rows[stage] = dict(visual=visual,ms=ms,step=row['steps'],tag=key)
    arrival = d['third_arrival']
    check(arrival['q']==d['cycles']['2']['actions'][4]['before']['psm2']['q'],'different recorded blade')
    return dict(rows=rows,pose=arrival['q'],authority=False)


def predict(pin):
    cfg = plan(pin)
    check(not OUT.exists(),'reused optical transfer')
    raw = {}
    with patch.dict(replay.old.host.packet.VIEWS,work=replay.old.window.VIEW):
        for g,selected in cfg['cases'].items():
            raw[g] = {n:observe(g,n) if n in selected else None for n in SLOTS}
            print(g,len(selected),flush=True)
    check(cfg==plan(pin),'changed inputs')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',raw)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1]=='--predict','supply receipt')
    predict(sys.argv[2])
