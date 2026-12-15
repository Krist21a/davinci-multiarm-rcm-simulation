"""Retrospective test of orientation agreement before accepting a closed tip measurement."""
import argparse
from pathlib import Path

import numpy as np

import phase4_entry_offset as entry
from phase4_entry_offset import archive,correction,fixture,legacy,projection,reach,read,require,sha,write,seq
import phase4_entry_direction as sensor

ID = 'phase4_entry_direction_v1'
SPEC = entry.ROOT/'config/learn'/(ID+'.json')
HOME = entry.ROOT/'validation/task'/ID
DATA = fixture.DATA/ID
LIGHT,ESTIMATES = DATA/'optical',DATA/'orientation'
SLOTS = entry.SLOTS[1:]
KEYS = entry.KEYS
PARENT = fixture.HOME/'reach/summary.json'


def setup():
    spec = read(SPEC)
    parent = read(PARENT)
    require(spec['id']==ID and spec['source']==sha(PARENT)==sha(entry.JOINTS/'summary.json')
            and not parent['passed'] and not parent['online'] and parent['lock']==spec['lock']
            and parent['all']['unavailable']==7 and entry.verify(entry.JOINTS,parent['lock'])==
            dict(optical=parent['optical']),'wrong entry result')
    start = entry.verify(entry.LIGHT,parent['optical'])
    require(start==entry.setup(parent['capture']) and start['interruption']['unavailable']==['view_0']
            and list(SLOTS)==[f'view_{i}' for i in range(1,8)],'unexpected coverage')
    files = [SPEC,PARENT,Path(__file__),Path(sensor.__file__),Path(sensor.surface.__file__),
             sensor.surface.GEOMETRY,Path(sensor.surface.sensor.__file__),Path(entry.__file__),
             Path(correction.__file__),Path(projection.__file__),Path(sensor.work.__file__)]
    require(sha(sensor.surface.GEOMETRY)==sensor.surface.PIN,'geometry changed')
    return dict(sources={p.relative_to(entry.ROOT).as_posix():sha(p) for p in files},
                calibration=sha(entry.LIGHT/'start.json'),prior=sha(PARENT),slots=SLOTS,keys=KEYS)


def lock(folder,files):
    require(list(files)==SLOTS,'incomplete slots')
    write(folder/'lock.json',dict(start=sha(folder/'start.json'),files=files))
    print(folder.name,sha(folder/'lock.json'),flush=True)


def verify(folder,pin):
    seal = read(folder/'lock.json')
    require(pin==sha(folder/'lock.json') and sha(folder/'start.json')==seal['start']
            and list(seal['files'])==SLOTS and all(sha(folder/(s+'.json'))==v
            and list(read(folder/(s+'.json')))==KEYS for s,v in seal['files'].items()),'broken seal')
    return read(folder/'start.json')


def observe(pin):
    require(pin==sha(SPEC) and not DATA.exists(),'unexpected plan or repeated observation')
    plan = setup()
    LIGHT.mkdir(parents=True,exist_ok=False)
    write(LIGHT/'start.json',plan)
    files,known = {},set()
    with sensor.channel(*archive.constants()) as worker:
        for slot in SLOTS:
            frames = read(entry.LIGHT/(slot+'.json'))
            records = {}
            for key in KEYS:
                frame = frames[key]['sha256']
                require(frame not in known and frames[key]['issue']!='interrupted_slot','unavailable frame')
                known.add(frame)
                inputs = seq.frame(entry.OUT/slot,key,frames)
                rec = entry.expose(worker,inputs)
                if not rec['issue']:
                    obs = rec['call']['observation']
                    require(set(obs)=={'digest','bound','axes','half_mm','depth_check_mm'}
                            and obs['digest']==entry.pixel_digest(inputs),'invalid direction evidence')
                    projection.orthogonal(obs['axes'])
                records[key] = dict(rec,sha256=frame)
            path = LIGHT/(slot+'.json')
            write(path,records)
            files[slot] = sha(path)
    lock(LIGHT,files)


def difference(a,b):
    return max(reach.angle(x,y) for x,y in zip(projection.orthogonal(a),projection.orthogonal(b),strict=True))


def agreement(angle):
    require(np.isfinite(angle) and 0.<=angle<=180.,'invalid rotation angle')
    return 'compatible' if angle<=.10 else 'misaligned' if angle>.30 else 'unknown'


def orient(config,q,call,rotation):
    """Orientation-only calculation at fixed encoder TCP, never an action or target."""
    model,limits,plan = config
    q = projection.array(q,(6,))
    require(projection.in_limits(q,limits,plan['shaft_abs_max_deg']) and call['bound']
            and not call['late'] and 0.<=call['reader_ms']<=call['ms']<=200.,'unusable reference')
    obs = call['observation']
    require(obs['bound'] and obs['digest'] and .15<obs['half_mm']<.45
            and 0.<=obs['depth_check_mm']<=.25,'weak reference')
    frame = projection.orthogonal(obs['axes'])@projection.orthogonal(rotation).T
    pose = model.pose(q)
    angle = difference(frame,projection.aligned_basis(model,pose))
    z,x = correction.desired_axes(model,frame)
    solution = projection.tool_pose.solve(model.pose,q,limits,pose[:,3],z,x,yaw_col=0,
                                          tol_p=projection.POSITION_M,tol_axis=projection.ANGLE_RAD)
    point = projection.array(solution['q'],(6,))
    solved = model.pose(point)
    shift = float(np.linalg.norm(solved[:,3]-pose[:,3])*1000.)
    ok = (solution['converged'] and solution['pos_err_m']<projection.POSITION_M
          and max(solution['axis_err_rad'],solution['yaw_axis_err_rad'])<projection.ANGLE_RAD
          and x@solved[:,0]>0 and z@solved[:,2]>0 and shift<.001
          and projection.in_limits(point,limits,plan['shaft_abs_max_deg']))
    return dict(angle_deg=angle,state=agreement(angle),shift_mm=shift,q=point.tolist(),ok=bool(ok))


def project(pin):
    require(verify(LIGHT,pin)==setup(),'modified orientation inputs')
    plan = read(entry.LIGHT/'start.json')
    config = reach.constants()
    ESTIMATES.mkdir(exist_ok=False)
    write(ESTIMATES/'start.json',dict(optical=pin))
    files = {}
    for slot in SLOTS:
        records = {}
        prior = read(entry.JOINTS/(slot+'.json'))
        yaw = plan['yaw'][entry.SLOTS.index(slot)]
        for key,rec in read(LIGHT/(slot+'.json')).items():
            require(prior[key]['sha256']==rec['sha256'],'different photograph')
            q = prior[key]['joints']
            row = records[key] = dict(sha256=rec['sha256'],joints=q,issue=rec['issue'])
            if not row['issue']:
                try:
                    row['estimate'] = orient(config,q,rec['call'],plan['rotations'][str(yaw)])
                except (ValueError,TypeError,KeyError,np.linalg.LinAlgError) as exc:
                    row['issue'] = str(exc)
        file = ESTIMATES/(slot+'.json')
        write(file,records)
        files[slot] = sha(file)
    lock(ESTIMATES,files)


def assess(config,row,obs,tcp,frame):
    model,limits,plan = config
    expected = difference(projection.aligned_basis(model,tcp),frame)
    actual = 'compatible' if expected<=.20 else 'misaligned'
    result = dict(physical_deg=expected,actual=actual,ok=False,state='unknown',ms=obs['ms'],issue=row['issue'])
    if row['issue']:
        return result
    pred = row['estimate']
    origin = model.pose(np.asarray(row['joints']))
    q = projection.array(pred['q'],(6,))
    solved = model.pose(q)
    fk = float(1000.*np.linalg.norm(origin[:,3]-tcp[:,3]))
    bias = reach.rotation_error(origin[:,:3],tcp[:,:3])
    error = abs(pred['angle_deg']-expected)
    shift = float(1000.*np.linalg.norm(origin[:,3]-solved[:,3]))
    axes = difference(projection.aligned_basis(model,solved),frame)
    require(agreement(pred['angle_deg'])==pred['state'] and abs(pred['shift_mm']-shift)<1.e-9,
            'unbound orientation estimate')
    ok = (pred['ok'] and pred['state']==actual and error<=.10 and fk<=.010 and bias<=.20
          and shift<.001 and axes<=.20 and projection.in_limits(q,limits,plan['shaft_abs_max_deg'])
          and 0.<=obs['ms']<=200.)
    return dict(result,angle_deg=pred['angle_deg'],state=pred['state'],fk_mm=fk,fk_deg=bias,ok=bool(ok),
                discrepancy_deg=error,shift_mm=shift,solved_deg=axes)


def summarize(rows):
    require([(r['slot'],r['key']) for r in rows]==[(s,k) for s in SLOTS for k in KEYS]
            and len({r['sha256'] for r in rows})==49,'wrong denominator')
    totals = {}
    for label in ('compatible','misaligned'):
        group = [r for r in rows if r['actual']==label]
        totals[label] = dict(n=len(group),ok=sum(r['ok'] for r in group),
                             detected=sum(r['state']==label for r in group))
    bad = [r for r in rows if not r['prior_ok']]
    detected = sum(r['state']=='misaligned' for r in bad)
    maxima = {k:max((r[k] for r in rows if k in r),default=None) for k in
              ('ms','shift_mm','solved_deg','discrepancy_deg')}
    passed = (totals['compatible']['ok']==35 and totals['misaligned']['ok']==14
              and len(bad)==detected==14)
    return dict(totals=totals,maximum=maxima,prior_failures=len(bad),detected=detected,passed=passed)


def score(pin):
    light = verify(ESTIMATES,pin)['optical']
    plan = verify(LIGHT,light)
    require(plan==setup(),'changed inputs')
    parent = read(PARENT)
    labels = fixture.HOME/'reach/scores.json'
    require(sha(labels)==parent['scores'],'changed entry comparison')
    older = {r['sha256']:r for r in read(labels)['rows']}
    config = reach.constants()
    rows = []
    done = read(entry.OUT/'finish.json')['slots']
    for slot in SLOTS:
        folder = entry.OUT/slot
        require(sha(folder/'support.npz')==done[slot]['support'],'changed native frame')
        with np.load(folder/'support.npz',allow_pickle=False) as f:
            frame = projection.orthogonal([f['u'],f['v'],np.cross(f['u'],f['v'])])
        photos = read(LIGHT/(slot+'.json'))
        log = read(folder/'run.json')
        for key,row in read(ESTIMATES/(slot+'.json')).items():
            digest = row['sha256']
            prior = older[digest]
            jaw,_,_,side = legacy.labels(folder,log,key,digest)
            require(jaw=='closed' and np.array_equal(side['q'],row['joints']) and digest==photos[key]['sha256']
                    and prior['slot']==slot and prior['key']==key,'changed physical pose')
            result = assess(config,row,photos[key],side['tcp'],frame)
            rows.append(dict(slot=slot,key=key,sha256=digest,prior_ok=prior['ok'],pose=prior['pose'],**result))
    report = summarize(rows)
    require(verify(ESTIMATES,pin)==dict(optical=light) and verify(LIGHT,light)==plan==setup(),'archive changed')
    write(ESTIMATES/'scores.json',rows)
    write(ESTIMATES/'summary.json',dict(prior=plan['prior'],optical=light,lock=pin,**report,
                                       scores=sha(ESTIMATES/'scores.json'),new_families=0,
                                       online=False,qualification=False,closure_authority=False))
    print('summary',sha(ESTIMATES/'summary.json'),report,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('observe','project','score'))
    parser.add_argument('--pin',required=True)
    args = parser.parse_args()
    dict(observe=observe,project=project,score=score)[args.action](args.pin)
