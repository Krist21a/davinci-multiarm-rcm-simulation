"""Score three previously opened image collections only after a joint optical lock."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

import phase4_blade_profile_fit as calibration
from phase4_blade_profile_fit import ROOT, ID, HOME, read, sha, require, write, direct, old
import phase4_blade_channel as camera

FIT = '54911ebd419997f7d6a1a1ce410592a4d1687acca5a26a8311828d530b99ba9b'
PILOTS = {old.previous.trial.HOME.name:'phase4_blade_projected_v1',
          old.previous.trial.pilot.HOME.name:'phase4_blade_medial_v1'}
SCRIPT = Path(__file__)
MECHANICS = ROOT/'config/task/bilateral_cut_v1.json'
pilot = old.previous


def sources():
    fit = read(HOME/'fit.json')
    require(sha(HOME/'fit.json')==FIT and read(HOME/'start.json')==calibration.registration()
            and all(sha(HOME/(k+'.json'))==fit[k] for k in ('geometry','scoring','start'))
            and sha(HOME/'geometry.json')==camera.PIN and read(HOME/'geometry.json')==camera.calibration()
            and sha(HOME/'scoring.json')==sha(old.fit.OLD/'scoring.json'), 'changed blade fit')
    files = [SCRIPT,Path(camera.__file__),MECHANICS,*[HOME/(k+'.json')
             for k in ('geometry','scoring','start','fit')]]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in files}


def setup(root):
    previous,groups,files = old.setup(root)
    return dict(previous=previous,sources=sources(),fit=FIT),groups,files


def joint(base):
    names = {}
    for name,dest in PILOTS.items():
        folder = base/dest
        start,groups,_ = setup(base/name)
        lock = read(folder/'lock.json')
        require(sha(folder/'start.json')==lock['start'] and read(folder/'start.json')==start
                and list(lock['files'])==list(groups)
                and all(sha(folder/(k+'.json'))==v for k,v in lock['files'].items()), 'pilot drift')
        names[name] = sha(folder/'lock.json')
    loc = base/ID
    lock = read(loc/'lock.json')
    require(sha(loc/'predict-start.json')==lock['start'] and list(lock['files'])==direct.SLOTS
            and all(sha(loc/(k+'.json'))==v for k,v in lock['files'].items()),'off-axis drift')
    return dict(pilots=names,off_axis=sha(loc/'lock.json'),sources=sources(),fit=FIT)


def predict(base,views):
    folder = base/ID
    require(not any((base/d).exists() for d in PILOTS.values()) and not (folder/'predict-start.json').exists()
            and not (folder/'joint.json').exists() and sha(folder/'fit.json')==FIT,'existing replay')
    sources()
    for name in PILOTS:
        setup(base/name)
    with patch.multiple(direct,registration=calibration.registration,sensor=calibration.sensor):
        direct.predict(views,folder,FIT)
    with patch.object(pilot,'setup',setup),patch.object(pilot.optics,'channel',camera.channel):
        for name,dest in PILOTS.items():
            pilot.predict(base/name,base/dest)
    write(folder/'joint.json',joint(base))
    print('joint',sha(folder/'joint.json'),flush=True)


def precision(rows,passed,n):
    seen = [r for r in rows if r['observed']]
    require(len(rows)==n,'missing denominator')
    tip = [r['tip_mm'] for r in seen]
    vector = [r['vector_mm'] for r in seen]
    ok = sum(t<.05 and v<.05 for t,v in zip(tip,vector,strict=True))
    return dict(n=n,seen=len(seen),within_50um=ok,tip_max_mm=max(tip,default=None),
                vector_max_mm=max(vector,default=None),tip_outside=sum(t>=.05 for t in tip),
                vector_outside=sum(v>=.05 for v in vector),inherited=passed,passed=passed and ok==n)


def decompose(base,name,current):
    """Read truth only here, after the lock. Compare old errors to the actual same-shutter aim."""
    root = base/name/'pilot'
    old_folder = base/old.PILOTS[name]
    previous = read(old.HOME.parent/old.PILOTS[name]/'scores.json')
    require(sha(old_folder/'lock.json')==read(old.HOME/'pilots.json')[name], 'changed former lock')
    cfg = read(MECHANICS)
    require(cfg['targets']==[3,5,7,9] and cfg['aim_before_diagonal_mm']==.1, 'wrong aim definition')
    rows = []
    for family,pin in read(old_folder/'lock.json')['files'].items():
        source = old_folder/(family+'.json')
        index = read(root/family/'acquired.json')
        archive = root/family/'mechanical.zip'
        require(sha(source)==pin and sha(archive)==index['mechanical'],'unbound earlier results')
        with ZipFile(archive) as z:
            for slot,calls in read(source).items():
                key = family+'/'+slot
                case = previous[key]
                log = json.loads(pilot.item(z,index,slot,'run.json'))
                with np.load(BytesIO(pilot.item(z,index,slot,'support.npz')),allow_pickle=False) as support:
                    v = support['v']
                for frame,before,after in zip(pilot.FRAMES[1:],case['rows'],current[key]['rows'],strict=True):
                    capture = log['captures'][frame[:-4]]
                    obs = calls[frame]['call']['result']['distance']
                    R,t = np.array(capture['cam_R']),np.array(capture['cam_t'])
                    raw = pilot.item(z,index,slot,'scoring/'+frame)
                    with np.load(BytesIO(raw),allow_pickle=False) as side:
                        require(side['frame_sha256'].item()==capture['sha256']==calls[frame]['pin']
                                and side['stamp'].item()==capture['stamp'] and not capture['closed']
                                and before['station']==after['station'],'different shutter')
                        tcp = side['tcp'][:,3]
                        nodes = side['nodes']
                    tip = (obs['tip_m']-R.T@(tcp-t))*1e6
                    edge = (obs['edge_m']-R.T@(nodes[-1,11:13].mean(0)-t))*1e6
                    require(abs(np.linalg.norm(tip)-1000.*before['tip_mm'])<1.e-6
                            and abs(np.linalg.norm(edge-tip)-1000.*before['vector_mm'])<1.e-6,'score drift')
                    k = before['station']
                    offset = case['offset_mm'] if k==9 else cfg['aim_before_diagonal_mm']
                    aim = .5*(nodes[k-1,11]+nodes[k,12])-offset*.001*v
                    rows.append(dict(key=key,frame=frame,old_tip_um=tip.tolist(),old_edge_um=edge.tolist(),
                                     actual_tcp_to_current_aim_um=float(np.linalg.norm(aim-tcp)*1e6),
                                     prior_over=before['vector_mm']>.05,
                                     new_within=after['observed'] and max(after['tip_mm'],after['vector_mm'])<.05))
    require(len(rows)==128,'missing decomposition')
    write(base/PILOTS[name]/'components.json',rows)
    stats = {}
    for tag,group in [('all',rows),('prior_over',[r for r in rows if r['prior_over']])]:
        tips = np.array([r['old_tip_um'] for r in group])
        stats[tag] = dict(n=len(group),max_edge_um=float(max(np.linalg.norm(r['old_edge_um']) for r in group)),
                          tip_rms_um=np.sqrt(np.mean(tips**2,axis=0)).tolist(),
                          depth_largest=int(np.sum(np.argmax(abs(tips),axis=1)==2)),
                          max_tcp_to_current_aim_um=max(r['actual_tcp_to_current_aim_um'] for r in group),
                          now_within=sum(r['new_within'] for r in group))
    return stats


def score(base,views,pin):
    folder = base/ID
    require(sha(folder/'joint.json')==pin and read(folder/'joint.json')==joint(base),'invalid joint lock')
    lock = read(folder/'joint.json')
    with patch.multiple(direct,registration=calibration.registration,sensor=calibration.sensor):
        direct.score(views,folder,FIT,lock['off_axis'])
    summary = read(folder/'summary.json')
    groups = {'off_axis':dict(summary=sha(folder/'summary.json'),**precision(
        [r for s in summary['slots'] for r in s['calls']],summary['passed'],32))}
    with patch.object(pilot,'setup',setup):
        for name,dest in PILOTS.items():
            pilot.score(base/name,base/dest,lock['pilots'][name])
            summary = read(base/dest/'summary.json')
            records = read(base/dest/'scores.json')
            groups[name] = dict(summary=sha(base/dest/'summary.json'),
                                **precision([r for s in records.values() for r in s['rows']],summary['passed'],128),
                                baseline=decompose(base,name,records),components=sha(base/dest/'components.json'))
    result = dict(joint=pin,groups=groups,passed=all(g['passed'] for g in groups.values()),
                  posthoc=True,qualification=False,online=False,closure_authority=False,new_families=0)
    write(folder/'precision.json',result)
    print({k:(s['within_50um'],s['tip_max_mm'],s['vector_max_mm']) for k,s in groups.items()})
    print('precision',sha(folder/'precision.json'),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('predict','score'))
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--views',type=Path,required=True)
    parser.add_argument('--pin')
    args = parser.parse_args()
    if args.action=='predict':
        predict(args.base,args.views)
    else:
        score(args.base,args.views,args.pin)
