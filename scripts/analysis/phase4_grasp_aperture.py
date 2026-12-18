"""Paired grasper aperture controls on captured native jaws. Prescribed offline poses only."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

import phase4_right_grasp_dynamics as original
from phase4_right_grasp_dynamics import capture,engine,ROOT,HOME,DATA,read,sha,check,emit,lock,SLOTS

ID = 'phase4_grasp_aperture_v1'
OUT = DATA/ID
PIN = 'b534b84cbff8a866f3f59b2fe43215ed4f10d542bbf21654fe6896033abfea4e'
ANGLES = (.075,.035,.020,.016)
CLOSED = (.00975,.00775)
STEP = .0025
CASES = {f'{i}_{mode}':(i,mode) for i in (0,1) for mode in ('same','left','right','both')}


def rotation(a,b):
    check(a.shape==b.shape and a.ndim==2 and a.shape[1]==3 and len(a)>3
          and np.isfinite(a).all() and np.isfinite(b).all(),'invalid face geometry')
    u,_,vt = np.linalg.svd((a-a.mean(0)).T@(b-b.mean(0)))
    R = u@vt
    shift = (b-a@R).mean(0)
    check(np.linalg.det(R)>0. and np.linalg.norm(a@R+shift-b,axis=1).max()<1.e-9,
          'rigid fit failed')
    return R,shift


def fit(faces):
    """V(q) = (V0 - pivot) R(q-q0) + pivot + (q-q0) slide in TCP coordinates."""
    ref = faces[0]
    axes,A,y = [],[],[]
    for q,face in zip(ANGLES[1:],faces[1:],strict=True):
        R,shift = rotation(ref,face)
        delta = q-ANGLES[0]
        axes.append(Rotation.from_matrix(R).as_rotvec()/delta)
        A.append(np.hstack(((np.eye(3)-R).T,delta*np.eye(3))))
        y.append(shift)
    axis = np.mean(axes,axis=0)
    check(abs(np.linalg.norm(axis)-1)<1.e-8 and np.max(np.abs(axes-axis))<1.e-8,
          'different aperture axes')
    model,_,rank,_ = np.linalg.lstsq(np.vstack(A),np.hstack(y),rcond=1.e-8)
    check(rank==5,'underdetermined slide')
    pivot,slide = model[:3],model[3:]
    def at(q):
        check(.004<=q<=ANGLES[0],'aperture outside range')
        delta = q-ANGLES[0]
        return (ref-pivot)@Rotation.from_rotvec(delta*axis).as_matrix()+pivot+delta*slide
    check(all(np.linalg.norm(x-at(q),axis=1).max()<1.e-9 for q,x in zip(ANGLES,faces,strict=True)),
          'invalid slide model')
    return at,slide


def calibrate(folder):
    new,errors,rates = [],[],[]
    with np.load(folder/'opening.npz',allow_pickle=False) as z:
        for arm,q in enumerate(CLOSED):
            for side in range(2):
                keys = [f'a{arm}_q{round(value*1e6)}_{side}' for value in (*ANGLES,q)]
                check(all(np.array_equal(z[key+'_faces'],z[keys[0]+'_faces']) for key in keys[1:]),
                      'changed triangle order')
                at,slide = fit([z[key] for key in keys[:-1]])
                errors.append(float(np.linalg.norm(at(q)-z[keys[-1]],axis=1).max()*1000))
                rates.append(slide)
                new.append(at(q-STEP).ravel().tolist())
    check(max(errors)<1.e-6 and max(np.linalg.norm(a) for a in rates[:2])<1.e-7 and
          np.linalg.norm(rates[2]-rates[3])<1.e-7 and .001<np.linalg.norm(rates[2])<.02,
          'unverified held-out aperture')
    return new,dict(max_error_mm=max(errors),slide_mm_rad=[float(np.linalg.norm(a)*1000) for a in rates])


def adjust(world,mode,vertices):
    check(mode in ('same','left','right','both') and len(vertices)==4,'invalid aperture intervention')
    # Keep each initial open/reseat command. Only the final closure on each arm may change.
    for a,(side,start) in enumerate((('left',29),('right',15))):
        if mode not in (side,'both'):
            continue
        q = CLOSED[a]
        target = q-STEP
        names = [f'new{a}_{j}' for j in range(2)]
        for j,key in enumerate(names):
            face = f'a{a}_q{round(q*1e6)}_{j}'
            world.code += 'S.shapes["'+key+'"]={'+engine.lab.simtools.lua(vertices[2*a+j])+',S.shapes["'+face+'"][2]}\n'
        world.code += f"""for k={start},#S.angles do
    assert(math.abs(S.angles[k][{a+1}]-{q})<1e-9)
    S.angles[k][{a+1}]={target}
    S.tags[k][{2*a+1}],S.tags[k][{2*a+2}]="{names[0]}","{names[1]}"
end
"""


def plan():
    root = HOME/original.ID
    r = read(root/'summary.json')
    check(sha(root/'summary.json')==PIN and r['completed']==0 and r['trials']==40
          and r['scores']==sha(root/'scores.json') and original.plan()==read(root/'start.json')
          and not r['selected'],'changed position assessment')
    cfg = read(HOME/capture.ID/'registration.json')['prior']['adaptation']
    check(cfg['tighten_rad']==STEP and cfg['minimum_angle_rad']==.004 and
          all(engine.transfer.adaptive.correction(cfg,'probe',q)==round(q-STEP,9) for q in CLOSED),
          'changed closure protocol')
    files = [Path(__file__),Path(original.__file__),root/'summary.json',root/'scores.json',
             HOME/capture.ID/'registration.json',ROOT/'src/instruments/capability_guard.lua']
    return dict(id=ID,slots=SLOTS,source=PIN,positions_mm=original.POSITIONS[:2],cases=list(CASES),
        sources={**original.plan()['sources'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
        original_rad=list(CLOSED),step_rad=STEP,measured_rad=list(ANGLES),
        design='Exploratory paired screen. Original PSM3 position and previously tested minus 0.30 mm '
               'shift. Compare unchanged, left only, right only or both final apertures tightened by '
               'one existing setup increment. Start right at its first closure, left only on its final '
               'reseat. Keep all other commands. Fit rigid rotation and moving pivot from each of four '
               'larger measured apertures. Withhold both original closed positions and require every '
               'vertex within 1e-6 mm before extrapolation. Repeat all 8 original histories unchanged. '
               'Same native PBD, stroke, 30 paired increments, alarms, depth, reference drift, transfer '
               'and six-step hold. Require four complete runs per candidate. Rank by smallest maximum '
               'drift then fewer changes. No measured force, automatic angle tuning, new cuts, collision '
               'or RCM verification, activation or Q credit.')


def trial(job):
    slot,key = job
    index,mode = CASES[key]
    folder = capture.OUT/slot
    world = engine.OpenReplay(folder)
    vertices,stats = calibrate(folder)
    adjust(world,mode,vertices)
    record = engine.simulate(world,original.POSITIONS[index],'pulse',compare=key=='0_same')
    return dict(record=record,geometry=stats,key=key)


def predict():
    info = plan()
    pins = read(HOME/capture.ID/'lock.json')
    check(capture.seal()==pins,'changed input records')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    jobs = [(s,key) for key in CASES for s in SLOTS]
    rows = {s:{} for s in SLOTS}
    with ProcessPoolExecutor(6) as pool:
        for (s,key),reply in zip(jobs,pool.map(trial,jobs),strict=True):
            rows[s][key] = reply
            if s==SLOTS[-1]:
                print('records',len(rows[s])*len(SLOTS),flush=True)
    check(capture.seal()==pins and plan()==info,'changed input records')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def summarize(rows):
    check(list(rows)==list(SLOTS) and all(list(r)==list(CASES) for r in rows.values()),
          'missing aperture runs')
    previous = read(HOME/original.ID/'scores.json')
    groups = {}
    for key,(index,mode) in CASES.items():
        records = []
        for s in SLOTS:
            row = rows[s][key]
            check(row['key']==key and row['geometry']['max_error_mm']<1.e-6 and
                  row['geometry']==rows[s]['0_same']['geometry'],'different face model')
            r = row['result']
            if mode=='same':
                check(r==previous[s][index],'changed original motion')
            p = original.POSITIONS[index]
            check(r['position_mm']==p,'different approach')
            # Verify on-motion consistency for each alternative. It has no live ground-truth preload.
            if mode!='same' and index==0:
                check(r['mode']=='pulse' and r['verification']['steps']==0,'not a new prescription')
                review_motion(r)
            else:
                original.review(r,p)
            records.append(r)
        passed = sum(r['completed'] for r in records)
        groups[key] = dict(completed=passed,started=sum(r['last_tick']>353 for r in records),
                           supported_mm=[r['supported_mm'] for r in records],
                           alarms=[r['alarms'] for r in records],
                           worst_slip_mm=max(max(r['max_drift_mm']) for r in records) if passed==4 else None)
    candidates = [k for k,v in groups.items() if v['completed']==4]
    def rank(k):
        i,mode = CASES[k]
        return groups[k]['worst_slip_mm'],i+int(mode!='same')+int(mode=='both')
    return dict(trials=32,controls=8,groups=groups,completed=sum(v['completed'] for v in groups.values()),
                eligible=len(candidates),selected=min(candidates,key=rank,default=None),
                max_mesh_error_mm=max(g['0_same']['geometry']['max_error_mm'] for g in rows.values()),
                new_cuts=0,live_changes=0,authority=False,qualification=False)


def review_motion(r):
    clean = r['last_tick']-int(bool(r['alarms']))
    check(-30<r['last_tick']<=419 and r['completed']==(clean==419) and (r['completed'] or r['alarms'])
          and r['supported_mm']==.05*(min(60,max(0,clean-353))//2),'changed stop')
    if r['completed']:
        check(len(r['transfer_mm'])==len(r['minimum_deep'])==len(r['retained'])==len(r['max_drift_mm'])==2
              and min(r['transfer_mm'])>=.16 and min(r['minimum_deep'])>=2 and min(r['retained'])>=3
              and max(r['max_drift_mm'])<.15 and r['peak_strain']<=.25,'unverified finish')


def score(pin):
    check(sha(OUT/'lock.json')==pin and lock(OUT)==read(OUT/'lock.json')
          and plan()==read(OUT/'start.json'),'unsealed jaw screen')
    rows = {s:{k:dict(key=r['key'],geometry=r['geometry'],result=engine.grade(r['record']))
               for k,r in group.items()} for s,group in read(OUT/'predictions.json').items()}
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected jaw screen seal')
        score(sys.argv[2])
