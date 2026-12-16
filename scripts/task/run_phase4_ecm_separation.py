"""Compare conservative broad-phase rejection against the full native veto at each closed ECM pose."""
from hashlib import sha256
from pathlib import Path
import math
import shutil
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

import phase4_ecm_bounds_packed as geometry
from phase4_ecm_bounds import previous,ROOT,HOME,DATA,read,sha,check,emit,pilot,scene
from run_phase4_ecm_groups_v2 import SLOTS,ROLES,physical,pairs,prior,PLAIN

ID = 'phase4_ecm_separation_v1'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
BASE = HOME/geometry.ID
PIN = 'fc64d942c9d03fbcfe503a5e4c39820df662076a50228cb6d12f41b1f456be1c'
LUA = Path(__file__).with_name('phase4_ecm_separation.lua')


def catalog():
    rows = read(BASE/'boxes.json')
    shapes = []
    for name,v in rows.items():
        pose,size = v['pose'],v['size']
        axes = Rotation.from_quat(pose[3:]).as_matrix()*(np.asarray(size)*.5)
        shapes.append(dict(name=name,pose=pose,size=size,axes=axes.ravel().tolist()))
    edges,_,_ = previous.partition(scene.expected())
    return shapes,edges


def script():
    shapes,edges = catalog()
    spec = {'BOXES':shapes,'PAIRS':{'/'.join(k):i for i,k in enumerate(edges,1)},'PAD':geometry.PAD}
    code = LUA.read_text(encoding='ascii')
    for key,val in spec.items():
        token = '@'+key+'@'
        check(code.count(token)==1,'unbound extension')
        code = code.replace(token,scene.simtools.lua(val))
    return code


def staged(source,kind):
    code = PLAIN(source,kind)
    check(code.count('local function collisionFree(arm)')==1 and 'phase4GroupBegin' not in code,
          'unexpected controller')
    return code+'\n'+script()


def registration():
    previous_report = read(geometry.BASE/'summary.json')
    check(sha(geometry.BASE/'summary.json')==geometry.PIN and previous_report['physical']
          and previous_report['direct_pairs']==448704 and previous_report['states']==576,
          'different previous experiment')
    info = read(BASE/'summary.json')
    check(sha(BASE/'summary.json')==PIN and info['passed'] and info['exited']
          and sha(BASE/'start.json')==info['start'] and sha(BASE/'boxes.json')==info['boxes']
          and read(BASE/'start.json')==geometry.registration(),'unverified local boxes')
    for k,v in geometry.summary(read(BASE/'start.json'),read(BASE/'boxes.json')).items():
        check(info[k]==v,'unverified summary')
    batch = previous.registration()
    files = [Path(__file__),LUA,Path(geometry.__file__),BASE/'start.json',BASE/'boxes.json',BASE/'summary.json',
             geometry.BASE/'summary.json',geometry.BASE/'lock.json']
    sources = batch['acquisition_sources']
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed controller')
    batch.update(stage=ID,comparison=dict(pairs=779,objects=79,skin=10,pad_m=geometry.PAD,
             boxes=PIN,extension=sha256(script().encode()).hexdigest(),authority=False,qualification=False,
             design='Replay the original closed unprinted trajectories. No imaging, motion changes, '
                    'draws, cut or permission. At all 576 interpolations alternate native first and '
                    'candidate first. Always run the native 779 pairs and veto on either failure. '
                    'In the alternative test fetch each shape transform and check live local boxes, '
                    'expand each face by 0.1 mm, reject strict world-axis separation only. Keep all '
                    'ten skin pairs including port tests direct. Reconstruct all 448704 decisions to '
                    'retain or separate in Python from the eight corners independently. Require '
                    'both tests to agree, all 828 original physical steps exact and both orderings '
                    'faster including bounds, retained pairs and all skin checks. Include zero times. '
                    'Initialization, binding verification outside each command, data logging and '
                    'host timing are not a claim about service latency or actual round trips.'))
    return batch


def worker(port,jobs):
    with patch.object(pairs.plain,'stage',staged),patch.object(prior,'sweep',previous.sweep):
        return prior.worker(port,jobs)


def seal():
    with patch.object(prior,'OUT',OUT):
        return prior.seal()


def topology():
    shapes,edges = catalog()
    names = [c['name'] for c in shapes]
    signs = np.array([[i,j,k] for i in (-1,1) for j in (-1,1) for k in (-1,1)])
    vertices = []
    for c in shapes:
        off = np.array(c['pose'])
        axes = Rotation.from_quat(off[3:]).as_matrix()
        vertices.append(off[:3]+(signs*np.array(c['size'])*.5)@axes.T)
    ordinary = [(i,names.index(a),names.index(b)) for i,(a,b) in enumerate(edges,1)
                if 'Patient_Skin' not in (a,b)]
    check(len(ordinary)==769,'wrong direct set')
    return np.array(vertices),np.asarray(ordinary).T


def selection(transforms,model):
    points,(serial,a,b) = model
    m = np.asarray(transforms,float)
    check(m.shape==(79,12) and np.isfinite(m).all(),'missing transform')
    m = m.reshape(-1,3,4)
    rotation = m[:,:,:3]
    check(np.max(np.abs(rotation@rotation.transpose(0,2,1)-np.eye(3)))<=1.e-8 and
          np.all(np.linalg.det(rotation)>0.),'non-rigid object')
    world = points@rotation.transpose(0,2,1)+m[:,:,3][:,None,:]
    low,high = world.min(1)-geometry.PAD,world.max(1)+geometry.PAD
    return serial[np.all((high[a]>=low[b])&(high[b]>=low[a]),axis=1)].tolist()


def measurements(stops):
    check(list(stops)==list(ROLES),'wrong visit set')
    model = topology()
    out = []
    for row in stops.values():
        check(len(row['stations'])==2,'wrong route')
        for view in row['stations']:
            samples = view['samples']
            check(len(samples)==9,'missing interpolation')
            earlier = None
            for item in samples:
                ordinal = len(out)+1
                check(ordinal==item['ordinal'] and item['actual'] is True and item['ok'] is True
                      and item['ports'] is True and item['ordinary'] is True,'refusal or disagreement')
                ids = item['selection']
                check(len(set(ids))==len(ids) and sorted(ids)==selection(item['matrices'],model),
                      'unverified overlap')
                start,mid,end = item['clock']
                first = ordinal%2==1
                t0,t1 = (mid,end) if first else (start,mid)
                split,narrow = item['split'],item['narrow']
                check(all(math.isfinite(t) for t in (start,mid,end,split,narrow)) and
                      start<=mid<=end and t0<=split<=narrow<=t1 and (earlier is None or earlier<=start),
                      'invalid simulator clock')
                earlier = end
                out.append(dict(native_first=first,retained=len(ids)+10,native=1000*((mid-start) if first else (end-mid)),
                                candidate=1000*(t1-t0),boxes=1000*(split-t0),ordinary=1000*(narrow-split),
                                skin=1000*(t1-narrow)))
            check(sum(x['native']+x['candidate'] for x in out[-9:])<=view['command_ns']*1.e-6+2.,
                  'times exceed command duration')
    check(len(out)==144,'missed guard')
    return out


def summary(scores):
    check(list(scores)==SLOTS and all(len(s['samples'])==144 for s in scores.values()),'incomplete slots')
    records = [row for slot in scores.values() for row in slot['samples']]
    for r in records:
        check(all(math.isfinite(r[k]) and r[k]>=0. for k in ('native','candidate','boxes','ordinary','skin'))
              and abs(r['candidate']-sum(r[k] for k in ('boxes','ordinary','skin')))<1.e-8
              and 10<=r['retained']<=779,'unaccounted query or time')
    def mean(group):
        return {k:sum(r[k] for r in group)/len(group) for k in ('native','candidate','boxes','ordinary','skin')}
    split = [[r for r in records if r['native_first'] is f] for f in (True,False)]
    check([len(group) for group in split]==[288,288],'unbalanced order')
    before,after = map(mean,split)
    faster = all(g['native']>g['candidate'] for g in (before,after))
    valid = all(r['physical']['passed'] for r in scores.values())
    retained = [r['retained'] for r in records]
    return dict(states=len(records),direct_pairs=len(records)*779,retained=sum(retained),
                kept_min=min(retained),kept_max=max(retained),visits=32,trajectory_steps=828,
                physical=valid,native_first_ms=before,candidate_first_ms=after,mean_ms=mean(records),
                faster_in_both=faster,passed=valid and faster,authority=False,qualification=False,new_families=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==seal(),'unsealed evidence')
    batch = read(OUT/'registration.json')
    check(batch==registration(),'changed setup')
    scores = {}
    with patch.multiple(physical,OUT=OUT,stable_poses=previous.poses):
        calibration = {}
        for name in SLOTS:
            mechanical = physical.one(batch,name,calibration)
            log = read(OUT/name/'run.json')
            scores[name] = dict(physical=mechanical,samples=measurements(log['stops']))
    report = summary(scores)
    emit(OUT/'scores.json',scores)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    parser = pilot.parser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--collect',action='store_true')
    mode.add_argument('--score')
    args = parser.parse_args()
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong directories')
    if args.score:
        score(args.score)
    else:
        check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,'fresh F folders')
        batch = registration()
        if args.check:
            print('verified',ID,len(batch['acquisition_sources']),flush=True)
        else:
            pilot.collect(args,batch,worker)
            check(read(OUT/'registration.json')==registration(),'changed setup')
            emit(OUT/'lock.json',seal())
            print('seal',sha(OUT/'lock.json'),flush=True)
