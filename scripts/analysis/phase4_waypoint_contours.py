"""Compare jaw-only motion and tissue-only native contour transport on sealed WORK readouts."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

import phase4_preload_reference as base
from phase4_preload_reference import ROOT,HOME,DATA,SLOTS,read,sha,emit,check,lock
import phase4_surface_transport as optical
import phase4_waypoint_audit as links
import phase4_work_hold as work
import phase4_post_hold as physical
from phase4_hold_adjacent import span
from phase4_hold_face import source
from phase4_hold_alignment_worker import intrinsics

ID = 'phase4_waypoint_contours_v1'
OUT = DATA/ID
V7,V8 = 'phase4_relax_probe_v7','phase4_relax_probe_v8'
PINS = {V7:'891b4ea9bb043b59f9d894cb6d528441c13d0b1f2f8970dd873acee5d275bf4e',V8:'5e7f1b82533bd6b6ccd0723f3c844e004974d3e2cccee3a0d550eb8cec50788b'}
K = np.array([work.work.FOCAL]*2+[(n-1)*.5 for n in work.work.SHAPE[::-1]])
SCALE = K[0]/intrinsics(10)[0]
METHODS = ('parked','incremental')


def plan():
    paths = [Path(__file__),Path(optical.__file__),Path(links.__file__),Path(physical.__file__),
        Path(base.__file__),ROOT/'scripts/vision/phase4_plain_read.py',
        ROOT/'scripts/vision/phase4_open_visible_entry.py',ROOT/'scripts/learn/s1b_planes_v4.py',
        ROOT/'scripts/task/phase4_hold_adjacent.py',Path(work.work.__file__)]
    for name,pin in PINS.items():
        p = HOME/name/'recovery'
        s = read(p/'summary.json')
        check(sha(p/'summary.json')==pin and sha(p/'scores.json')==s['scores']
              and sha(p.parent/'lock.json')==s['physical'] and sha(p/'lock.json')==s['lock'],
              'changed rehearsal')
        paths.extend([p/'summary.json',p/'scores.json',p/'lock.json',p.parent/'lock.json'])
    return dict(id=ID,parents=PINS,sources={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
        design='Post hoc development only. Every passive and live exposure after return in V7 and V8. '
               'Find outer image displacement from oriented surface and wall gradients only, suppress '
               'tool edges. Measure adjacent tool separately, never substitute tool travel for surface '
               'motion. Compare anchored and sequential forward/backward matching, native tissue depth '
               'planes, same-shutter HD inner measurements and the original three-row width limits. '
               'Preserve the loaded-to-park baseline. Report same-row physical comparison and independent '
               'all-row direction after the image lock. Never use an accumulated displacement after '
               'loss. No action, re-entry, slip threshold, recovery claim or qualification.')


def sample(a,b,station,inner,chain):
    obs = optical.sample(a,b,station,inner,K,SCALE)
    if obs is None:
        return None
    delta = span(*(dict(facts=dict(xyz=obs[k])) for k in ('start','current')))
    return dict(obs,local=delta,measurement=links.cumulative([*chain,delta]))


def history(key):
    p,files,d = base.history(key)
    prefix = p.parent/'recovery'
    check(sha(prefix/'lock.json')==sha(HOME/p.parent.name/'recovery/lock.json')
          and read(prefix/'lock.json')==lock(prefix),'unlocked optical result')
    records = read(prefix/'predictions.json')[p.name]
    if p.parent.name==V8:
        records = {k:v['direct'] for k,v in records['measurements'].items()}
    tags = d.get('waypoints',[])+d.get('recovery',{}).get('observed',[])
    check(list(records)==tags,'different observation list')
    return p,files,d,records


def predict_one(key):
    p,files,d,records = history(key)
    if not records:
        return {}

    def image(tag):
        q = p/(tag+'.npz')
        check(sha(q)==files[p.name+'/'+q.name],'changed photo')
        with np.load(q,allow_pickle=False) as z:
            check(z.files==['rgb','depth','valid'],'extra channel')
            rgb,depth,valid = arrays = tuple(z[k] for k in z.files)
        check(np.array_equal(depth>0,valid) and np.isfinite(depth).all() and
              source.sensor.optics.fingerprint(arrays)==d[tag]['digest'],'different WORK')
        return rgb,depth

    reference = image('second_park')
    start = d['hold']['second_park']['reply']['current']
    check(start['measurement']['action']=='in_band','unconfirmed park')
    station = start['facts']['xyz']
    previous,here = reference,station
    chain = [start['measurement']]
    row = {}
    for tag,event in records.items():
        current = image(tag)
        check(event['ids']==[d['hold']['arrival']['ids'][0],source.sensor.optics.fingerprint(
            source.select(current,source.axes(10)))],'changed optical inputs')
        inner = np.asarray(event['reply']['current']['facts']['xyz'])[:,2]
        direct = sample(reference,current,station,inner,chain[:1])
        step = None if here is None else sample(previous,current,here,inner,chain)
        row[tag] = dict(parked=direct,incremental=step,digest=d[tag]['digest'])
        previous = current
        if step is not None and step['measurement']['usable']:
            chain.append(step['local'])
            here = step['current']
        else:
            here = None
    return row


def predict():
    spec = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',spec)
    raw = {n+'/'+s:predict_one(n+'/'+s) for n in PINS for s in SLOTS}
    check(spec==plan(),'changed input')
    emit(OUT/'predictions.json',raw)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def diagnose(item,expected,nodes,i):
    if item is None:
        return dict(action='unavailable',correct=False)
    m = item['measurement']
    truth = physical.grade(m,nodes[143],nodes[i])
    jaw = item['jaw']
    tool = jaw['forward']['uv'] if jaw and jaw['valid'] else None
    moves = {k:r['forward']['uv'] for k,r in item['stock'].items() if r and r['valid']}
    med = np.median(list(moves.values()),axis=0).tolist() if moves else None
    diff = float(np.linalg.norm(np.subtract(med,tool))) if med and tool else None
    return dict(action=m['action'],mm=m['e_out_mm'],rows=m['rows'],physical=truth,
                correct=bool(truth and truth['agrees'] and m['action']==expected),stock=med,
                tracks=moves,jaw=tool,relative_px=diff)


def grade(raw):
    check(list(raw)==[n+'/'+s for n in PINS for s in SLOTS],'changed population')
    rows = {}
    for key,packets in raw.items():
        p,files,d,records = history(key)
        row = rows[key] = {}
        check(list(records)==list(packets),'missing view')
        if not records:
            continue
        for file in ('support.npz','result.json'):
            check(sha(p/file)==files[p.name+'/'+file],'changed physical state')
        with np.load(p/'support.npz',allow_pickle=False) as data:
            nodes,tcp = data['nodes'],data['tcp']
        monitor = read(p/'result.json')['monitor']
        check(nodes.shape==(len(monitor),14,24,3) and np.isfinite(nodes).all()
              and tcp.shape==(len(nodes),2,3,4) and np.isfinite(tcp).all(),'invalid trace')
        R,t = work.sensor.validate_camera(read(HOME/p.parent.name/'registration.json')['station'])

        def pixels(step):
            x = np.vstack((nodes[step,4:8,1],tcp[step,0,:,3]))
            return optical.rays((x-t)@R,K)

        def width(step):
            x = nodes[step,4:8]
            return 1000.*np.linalg.norm(x[:,1]-x[:,14],axis=1)

        last = 352
        for tag,v in packets.items():
            f = d[tag]
            i = f['before']['tick']-1
            check(v['digest']==f['digest'] and last<i<len(nodes) and f['stamp']==monitor[i]['time_s'],
                  'wrong exposure')
            delta = width(143)-width(i)
            value = float(np.median(delta))
            label = physical.action(value,float(np.median(abs(delta-value))))
            info = row[tag] = dict(actual_mm=value,expected=label,tick=i+1)
            for k,origin in zip(METHODS,(352,last),strict=True):
                result = info[k] = diagnose(v[k],label,nodes,i)
                motion = pixels(i)-pixels(origin)
                result['material_px'] = np.median(motion[:4],axis=0).tolist()
                result['tool_px'] = motion[-1].tolist()
                for field,name in (('stock','material'),('jaw','tool')):
                    if result.get(field) is not None:
                        error = np.subtract(result[field],result[name+'_px'])
                        result[field+'_error_px'] = float(np.linalg.norm(error))
            last = i
    return rows


def summarize(rows):
    check(list(rows)==[n+'/'+s for n in PINS for s in SLOTS],'changed population')
    all_rows = [v for r in rows.values() for v in r.values()]

    def stats(samples,k):
        counts = dict(Counter(v[k]['action'] for v in samples))
        errors = [abs(v[k]['physical']['error_mm']) for v in samples if v[k].get('physical')]
        return dict(actions=counts,correct=sum(v[k]['correct'] for v in samples),
                    measured=len(errors),mae_mm=float(np.mean(errors)) if errors else None,
                    false_pull=sum(v[k]['action']=='would_pull' and v['expected']!='would_pull' for v in samples),
                    false_normal=sum(v[k]['action']=='in_band' and v['expected']!='in_band' for v in samples))

    classes = {label:{k:stats([v for v in all_rows if v['expected']==label],k) for k in METHODS}
               for label in sorted({v['expected'] for v in all_rows})}
    return dict(classes=classes,n=len(all_rows),episodes=sum(bool(r) for r in rows.values()),
                authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed comparison')
    rows = grade(read(OUT/'predictions.json'))
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,'seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction receipt')
        score(sys.argv[2])
