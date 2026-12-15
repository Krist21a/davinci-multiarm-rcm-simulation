"""Verify offline reach from current, pre-registered vision evidence and joint readbacks."""
import argparse
from pathlib import Path

import numpy as np

import phase4_approach_replay as history
from phase4_approach_replay import ROOT, archive, legacy, read, require, seq, sha, write
import phase4_optical_reach as projection

ID = 'phase4_optical_reach_v1'
SPEC = ROOT/'config/learn'/(ID+'.json')
HOME = ROOT/'validation/task'/ID
CAL = ROOT/'validation/task/m5_v3_rigid_fk_v2.json'
DESIGN = ROOT/'config/task/bilateral_cut_v1.json'
ARMS = ROOT/'config/instruments'
GROUPS = [(seq.ORDER[i],seq.ORDER[i+2],seq.ORDER[i+3]) for i in (0,5,10,15)]


def constants():
    data = read(CAL)
    require(data['qualified'] and data['authorizes_motion'] is False and data['max_position_mm']<=.01
            and data['max_orientation_deg']<=.2,'missing calibration')
    model = projection.CutterFK(**{k:np.asarray(v) if isinstance(v,list) else v
                                    for k,v in data['calibration'].items()})
    plan = read(DESIGN)
    role = read(ARMS/'roles.json')['arms']['psm2']
    require(role==dict(role='cutting',instrument='420179') and plan['max_advance_mm']==[3,2,2,2]
            and plan['shaft_abs_max_deg']==3 and plan['aim_before_diagonal_mm']==.10
            and plan['targets']==[3,5,7,9],'incorrect fixture')
    wrist = read(ARMS/'420179.json')['kinematics']
    arm, = [x['limits'] for x in read(ARMS/'rcm_config.json') if x['arm']=='psm2']
    roll,pitch,yaw = (wrist[k+'_limits_rad'] for k in ('roll','wrist_pitch','wrist_yaw'))
    limits = (np.array([-arm['yaw_deg'],-arm['pitch_deg'],arm['insertion_min'],roll[0],pitch[0],yaw[0]]),
              np.array([arm['yaw_deg'],arm['pitch_deg'],arm['insertion_max'],roll[1],pitch[1],yaw[1]]))
    return model,limits,plan


def setup(views,prior):
    spec = read(SPEC)
    summary = read(history.HOME/'summary.json')
    require(spec['id']==ID and all(sha(ROOT/k)==h for k,h in spec['sources'].items())
            and summary['passed'] and summary['approaches']==32 and summary['replay_passed']
            and sha(history.HOME/'summary.json')==sha(prior/'summary.json')==spec['parent']
            and sha(prior/'lock.json')==sha(history.HOME/'lock.json')==spec['lock']==summary['lock']
            and sha(prior/'scores.json')==summary['scores'],'incorrect input evidence')
    history.verify(views,prior,spec['lock'])
    constants()
    files = [SPEC,Path(__file__),Path(projection.__file__),Path(history.__file__),
             ROOT/'scripts/task/phase4_sensor.py',ROOT/'scripts/task/run_bilateral_cut_v1.py',
             ROOT/'scripts/task/sim_world.py',ROOT/'scripts/build/articulation.py']
    return dict(protocol=spec,sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                slots=seq.SLOTS,groups=[list(g) for g in GROUPS])


def joint(folder,log,key,pin):
    part = log['aux'] if key.startswith('aux/') else log
    name = Path(key).name
    meta = part['captures'][name]
    side = folder/Path(key).parent/'scoring'/(name+'.npz')
    require(pin==meta['sha256'] and meta['closed'] and sha(side)==part['scoring_sidecars'][name]['sha256'],
            'unbound joint reading')
    # Lazy NPZ access. Only read the image binding, timestamp and contemporaneous joints.
    with np.load(side,allow_pickle=False) as f:
        require(f['frame_sha256'].item()==pin and f['stamp'].item()==meta['stamp'],'mixed exposure')
        return projection.array(f['q'],(6,))


def predict(views,prior,out):
    start = setup(views,prior)
    out.mkdir(exist_ok=False)
    write(out/'start.json',start)
    seen = set()
    config = constants()
    files = {}
    for item in read(archive.PROOF/'summary.json')['slots']:
        slot = item['name']
        folder = views/slot
        require(sha(folder/'run.json')==item['run_sha256'],'unbound history')
        log = read(folder/'run.json')
        calls = read(prior/(slot+'.json'))
        predictions = []
        for group in GROUPS:
            for key in group[:2]:
                rec = calls[key]
                row = dict(key=key,sha256=rec['sha256'])
                predictions.append(row)
                require(rec['sha256'] not in seen,'reused photograph')
                seen.add(rec['sha256'])
                q = joint(folder,log,key,rec['sha256'])
                row['joints'] = q.tolist()
                try:
                    require(rec['issue'] is None and 0.<=rec['ms']<=200.,'unavailable view')
                    row['estimate'] = projection.project(*config,q,projection.visible(rec['call']))
                except (ValueError,KeyError,TypeError,np.linalg.LinAlgError) as exc:
                    row['issue'] = str(exc)
        path = out/(slot+'.json')
        write(path,predictions)
        files[slot] = sha(path)
    require(list(files)==seq.SLOTS and len(seen)==64,'missing input')
    write(out/'lock.json',dict(start=sha(out/'start.json'),files=files))
    print('lock',sha(out/'lock.json'),flush=True)


def verify(views,prior,out,pin):
    lock = read(out/'lock.json')
    require(pin==sha(out/'lock.json') and lock['start']==sha(out/'start.json')
            and read(out/'start.json')==setup(views,prior) and list(lock['files'])==seq.SLOTS
            and all(sha(out/(k+'.json'))==v for k,v in lock['files'].items()),'changed estimates')


def angle(a,b):
    return float(np.rad2deg(np.arccos(np.clip(a@b/np.linalg.norm(a)/np.linalg.norm(b),-1.,1.))))


def rotation_error(a,b):
    return float(np.rad2deg(np.arccos(np.clip((np.trace(a.T@b)-1.)*.5,-1.,1.))))


def assess(model,limits,plan,row,before,after,basis,i,advance):
    q = projection.array(row['joints'],(6,))
    require(np.array_equal(q,before['q']),'incorrect initial joints')
    score = dict(key=row['key'],advance=advance,ok=False)
    if 'issue' in row:
        return dict(score,issue=row['issue'])
    estimate = row['estimate']
    next_q = projection.array(estimate['q'],(6,))
    origin = model.pose(q)
    pose = model.pose(next_q)
    frame = projection.aligned_basis(model,origin)
    final = projection.aligned_basis(model,pose)
    old = before['tcp']
    nodes = after['nodes']
    station = plan['targets'][i]
    limit = plan['max_advance_mm'][i]
    backward = plan['aim_before_diagonal_mm']+(0 if advance else limit)
    target = 500.*(nodes[station-1,11]+nodes[station,12])-backward*basis[1]
    shift = 1000.*(pose[:,3]-origin[:,3])
    required = projection.array(estimate['delta_mm'],(3,))@frame
    error = history.distance(1000.*pose[:,3]-target)
    actual = history.distance(1000.*(pose[:,3]-after['tcp'][:,3]))
    fk = history.distance(1000.*(origin[:,3]-old[:,3]))
    orientation = rotation_error(origin[:,:3],old[:,:3])
    alignment = max(angle(a,b) for a,b in zip(frame,basis,strict=True))
    pointing = angle(final[1],basis[1])
    travel = history.distance(shift)
    residual = history.distance(shift-required)
    score.update(station=station,fk_mm=fk,fk_deg=orientation,alignment_deg=alignment,
                 pointing_deg=pointing,error_mm=error,archived_tcp_difference_mm=actual,
                 advance_mm=travel,limited=estimate['limited'],ik_error_mm=residual,
                 converged=estimate['ok'],at_limit=estimate['at_limit'])
    if advance:
        score['straight_error_mm'] = history.distance(1000.*origin[:,3]+limit*frame[1]-target)
    score['ok'] = bool(estimate['ok'] and estimate['advance'] is advance and
                       estimate['prefix']==(0,3,5,7)[i] and fk<=.010 and orientation<=.20
                       and alignment<=.20 and pointing<=.20 and error<.05 and residual<.001
                       and angle(pose[:,0],origin[:,0])<np.degrees(projection.ANGLE_RAD)
                       and angle(pose[:,2],origin[:,2])<np.degrees(projection.ANGLE_RAD)
                       and projection.in_limits(next_q,limits,plan['shaft_abs_max_deg'])
                       and shift@basis[1]>0 and (not advance or travel<=limit))
    return score


def summarize(scores):
    require(list(scores)==seq.SLOTS and all([(x['key'],x['advance']) for x in rows]==
            [(g[j],bool(j)) for g in GROUPS for j in range(2)] for rows in scores.values()),
            'missing measurements')
    result = {}
    for j,k in enumerate(('stage','advance')):
        rows = [x for slot in scores.values() for x in slot[j::2]]
        stats = {}
        for name in ('error_mm','archived_tcp_difference_mm','fk_mm','fk_deg','alignment_deg',
                     'pointing_deg','ik_error_mm','straight_error_mm'):
            values = [x[name] for x in rows if name in x]
            if values:
                stats[name] = dict(n=len(values),median=float(np.median(values)),maximum=max(values))
        result[k] = dict(n=len(rows),ok=sum(x['ok'] for x in rows),stats=stats,
                         solved=sum(x.get('converged',False) for x in rows),
                         clipped=sum(x.get('limited',False) for x in rows))
    return dict(groups=result,passed=all(v['n']==v['ok']==32 for v in result.values()))


def score(views,prior,out,pin):
    verify(views,prior,out,pin)
    config = constants()
    scores = {}
    for item in read(archive.PROOF/'summary.json')['slots']:
        slot = item['name']
        folder = views/slot
        require(sha(folder/'run.json')==item['run_sha256'] and sha(folder/'result.json')==item['result_sha256']
                and sha(folder/'support.npz')==read(folder/'result.json')['support_sha256'],'unbound trial')
        with np.load(folder/'support.npz',allow_pickle=False) as f:
            u,v = f['u'],f['v']
        basis = projection.orthogonal([u,v,np.cross(u,v)])
        calls = read(prior/(slot+'.json'))
        log = read(folder/'run.json')
        estimates = read(out/(slot+'.json'))
        require(len(estimates)==8,'missing estimate')
        rows = scores[slot] = []
        for i,group in enumerate(GROUPS):
            states = []
            for k,key in enumerate(group):
                jaw,_,_,state = legacy.labels(folder,log,key,calls[key]['sha256'])
                if i==k==0:
                    baseline = archive.damage.DamageBaseline(state['edges'])
                require(jaw==('open' if k==2 else 'closed')
                        and archive.damage.exact_endpoint(baseline.score(state['edges']),(0,3,5,7)[i]),
                        'invalid physical progress')
                states.append(state)
            for j,key in enumerate(group[:2]):
                row = estimates[2*i+j]
                require(row['key']==key and row['sha256']==calls[key]['sha256'],'mixed shutter')
                rows.append(assess(*config,row,states[j],states[j+1],basis,i,bool(j)))
        print(slot,sum(x['ok'] for x in rows),flush=True)
    report = summarize(scores)
    verify(views,prior,out,pin)
    write(out/'scores.json',scores)
    write(out/'summary.json',dict(lock=pin,scores=sha(out/'scores.json'),**report,posthoc=True,
                                  online=False,qualification=False,closure_authority=False,new_families=0))
    print('summary',sha(out/'summary.json'),report['passed'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('predict','score'))
    for key in ('views','prior','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--pin')
    args = parser.parse_args()
    if args.action=='predict':
        predict(args.views,args.prior,args.out)
    else:
        score(args.views,args.prior,args.out,args.pin)
