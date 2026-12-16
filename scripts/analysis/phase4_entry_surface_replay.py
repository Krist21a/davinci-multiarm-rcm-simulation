"""Lock single-shot surface localization before testing P1 staging against mechanical evidence."""
import argparse
from pathlib import Path
from time import perf_counter_ns

import numpy as np

import phase4_native_support as support
from phase4_native_support import (ROOT,RAW,SLOTS,sha,read,emit,require,host,archive,reach,
                                   optics,fsm,native)
import phase4_entry_surface as surface

ID = 'phase4_entry_surface_v1'
OUT = support.pilot.DATA/ID
PARENT = 'f2d63d9bad3cef00e3706c9c0247dacabde28eba5a829ac8bab62adeaa9d4ff9'
TAGS = ('loaded_ready',native.WORK)
geo = reach.projection


def registration():
    support.verify(PARENT)
    files = [Path(__file__),Path(support.__file__),Path(surface.__file__),Path(geo.tool_pose.__file__),
             Path(host.packet.__file__),Path(surface.work.bridge.__file__)]
    files.extend(ROOT/'scripts/vision'/('phase4_'+p+'.py') for p in
                 ('optical_tip','optical_tip_v2','plain_read','plain_work','work_chart','work_chart_v2'))
    return dict(id=ID,parent=PARENT,slots=SLOTS,tags=list(TAGS),
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                protocol='Known P1 development histories. Each native 36 degree exposure separately, no retries. '
                         'Primary ready, secondary closed parked diagnostic. Inspect surface only. Recover row0 '
                         'and orthogonal material axes in the camera. Apply calibrated ECM extrinsics on host. '
                         'Opening is minus material U. Lock before comparing against nodes and joint feedback. '
                         'At ready report frozen staging IK and independently the fixed P1 hinge correction. '
                         'Report both without selecting a solution. No commands, no progress classification.',
                limits='For each exposure require row0 and virtual 5 mm setback errors <=.40 mm, both axis '
                       'errors <=5 deg, loaded observation through host <=200 ms. No disk, worker startup, '
                       'rendering or post-lock IK included. Require 4/4 ready, report parked separately. '
                       'For calibrated IK require interior joints, shaft <=3 deg, position <1 um, axis errors '
                       '<.0001 rad and achieved setback within .40 mm. No staged moves from parked.',
                authority=False,qualification=False)


def staging(measurement,meta):
    require(measurement['observed'] is True and 10.5<measurement['length_mm']<12.
            and measurement['samples']>=24,'unreadable surface')
    R,t = geo.orthogonal(meta['cam_R']),geo.array(meta['cam_t'],(3,))
    p = geo.array(measurement['front_m'],(3,))
    u,v = (geo.array(measurement[k],(3,)) for k in ('u','v'))
    geo.orthogonal([u,v,np.cross(u,v)])
    require(.10<p[2]<.16,'out of range')
    point,d,op = R@p+t,R@v,-R@u
    proposal = dict(row0=point.tolist(),entrance=(point-.005*d).tolist(),
                    direction=d.tolist(),opening=op.tolist())
    fsm.valid_staging(proposal)
    return proposal


def decode(data,digest,meta):
    call = data['call']
    row = call['result']
    require(data['digest']==digest and data['stamp']==meta['stamp'] and meta['closed'] is True
            and meta['role']=='work' and abs(meta['focal']-960/np.tan(np.deg2rad(18)))<1.e-6,
            'wrong exposure')
    if (row['bound'] is not True or row['digest']!=digest or call['late'] is not False
            or not 0<=call['ms']<=200. or not row.get('observed')):
        return None
    return staging(row,meta)


def inputs(name):
    log = read(support.OUT/'start.json')['inputs'][name]
    for tag,key in zip(TAGS,('001_work','004_work'),strict=True):
        meta = log['frames'][key]
        stop = log['stops'][tag]
        require(stop['detail']==key and stop['stamp']==meta['stamp'],'stale shutter')
        yield tag,meta,host.packet.packet('work',support.arrays(RAW/name,key,meta))


def acquire():
    reg = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',reg)
    files = {}
    seen = set()
    with surface.channel(archive.constants()) as reader:
        for name in SLOTS:
            rows = {}
            for tag,meta,arrays in inputs(name):
                reader.reset()
                start = perf_counter_ns()
                digest = optics.fingerprint(arrays)
                require(digest not in seen,'duplicate')
                seen.add(digest)
                data = dict(digest=digest,stamp=meta['stamp'],call=reader.read(arrays))
                data['staging'] = decode(data,digest,meta)
                data['ms'] = (perf_counter_ns()-start)*1.e-6
                rows[tag] = data
            path = OUT/(name+'.json')
            emit(path,rows)
            files[path.name] = sha(path)
    require(reg==registration(),'changed registration')
    emit(OUT/'lock.json',dict(start=sha(OUT/'start.json'),files=files))
    print('lock',sha(OUT/'lock.json'),flush=True)


def calibrated(proposal,q,expected):
    model,limits,plan = reach.constants()
    pivot = model.blade_local()[0][0]
    a = np.arctan2(pivot[0],-pivot[2])
    c,s = np.cos(a),np.sin(a)
    d,op = proposal['direction'],proposal['opening']
    z,x = c*d+s*op,c*op-s*d
    ans = geo.tool_pose.solve(model.pose,q,limits,proposal['entrance'],z,x,yaw_col=0,
                              tol_p=geo.POSITION_M,tol_axis=geo.ANGLE_RAD)
    candidate = geo.array(ans['q'],(6,))
    pose = model.pose(candidate)
    err = float(np.linalg.norm(pose[:,3]-expected)*1.e3)
    reserve = float(4.5-np.max(abs(candidate[:2])))
    ok = (ans['converged'] and ans['pos_err_m']<geo.POSITION_M
          and max(ans['axis_err_rad'],ans['yaw_axis_err_rad'])<geo.ANGLE_RAD
          and geo.in_limits(candidate,limits,plan['shaft_abs_max_deg']) and reserve>=1.5
          and not np.allclose(candidate,q,rtol=0.,atol=1.e-6))
    return dict(ik=bool(ok),ok=bool(ok and err<=.40),reserve_deg=reserve,
                target_um=float(ans['pos_err_m']*1.e6),setback_mm=err)


def audit(name):
    data = read(OUT/(name+'.json'))
    require(list(data)==list(TAGS),'changed stops')
    frame,_,sides = support.mechanics(RAW/name)
    grades = {}
    for tag,meta,arrays in inputs(name):
        row = data[tag]
        decoded = decode(row,optics.fingerprint(arrays),meta)
        require(decoded==row['staging'] and 0<=row['call']['ms']<=row['ms'],'changed prediction')
        raw = row['call']['result']
        item = grades[tag] = dict(ms=row['ms'],visible=decoded is not None,accurate=False,
                                  reason=raw.get('reason'),bilateral=raw.get('bilateral'))
        if decoded is None or row['ms']>200.:
            continue
        proposal = fsm.valid_staging(decoded)
        side = sides[tag]
        p = side['nodes'][0,11:13].mean(0)
        expected = p-.005*frame[1]
        err = float(np.linalg.norm(proposal['row0']-p)*1000.)
        setback = float(np.linalg.norm(proposal['entrance']-expected)*1000.)
        angles = np.rad2deg(np.arccos(np.clip([-proposal['opening']@frame[0],
                                               proposal['direction']@frame[1]],-1.,1.)))
        item.update(row0_mm=err,setback_mm=setback,axis_deg=angles.tolist(),
                    accurate=bool(max(err,setback)<=.40 and max(angles)<=5.))
        if tag==TAGS[0]:
            item.update(frozen=support.staging(row,side,frame),
                        calibrated=calibrated(proposal,side['q'],expected))
    return grades


def summarize(grades):
    require(list(grades)==SLOTS and all(list(d)==list(TAGS) for d in grades.values()),'missing trial')
    results = {}
    for tag in TAGS:
        rows = [d[tag] for d in grades.values()]
        results[tag] = dict(visible=sum(r['visible'] for r in rows),accurate=sum(r['accurate'] for r in rows),
                            max_ms=max(r['ms'] for r in rows),late=sum(r['ms']>200. for r in rows),
                            **{k:max((r[k] for r in rows if k in r),default=None) for k in ('row0_mm','setback_mm')})
    ready = [d[TAGS[0]] for d in grades.values()]
    counts = {k:sum(r['accurate'] and r[k]['ok'] for r in ready) for k in ('frozen','calibrated')}
    return dict(views=results,ready_with_ik=counts,slots=len(ready),new_families=0,
                authority=False,online=False,qualification=False)


def score(pin):
    lock = read(OUT/'lock.json')
    require(sha(OUT/'lock.json')==pin and sha(OUT/'start.json')==lock['start']
            and registration()==read(OUT/'start.json') and list(lock['files'])==[s+'.json' for s in SLOTS]
            and all(sha(OUT/k)==v for k,v in lock['files'].items()),'changed evidence')
    grades = {s:audit(s) for s in SLOTS}
    result = summarize(grades)
    emit(OUT/'scores.json',grades)
    emit(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json')))
    print(result,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lock')
    args = parser.parse_args()
    if args.lock:
        score(args.lock)
    else:
        acquire()
