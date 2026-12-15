"""Paired WORK and REVIEW transport replay on the closed preflight, without controls."""
import argparse
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

import phase4_work_channel_replay as local
from phase4_work_channel_replay import ROOT, read, sha, write, require, work
import phase4_projected_pilot as trial
import phase4_camera_packet as camera

SPEC = ROOT/'config/learn/phase4_camera_packet_v1.json'
STORED = ROOT/'validation/task/phase4_work_channel_v1'
data = trial.pilot.delta


def setup(root):
    spec = read(SPEC)
    result = read(trial.HOME/'summary.json')
    reg = read(trial.PLAN)
    lock = read(root/'pilot/pred/lock.json')
    require(sha(trial.HOME/'summary.json') == spec['pilot'] == sha(root/'pilot/summary.json')
            and sha(trial.PLAN) == result['schedule'] and result['passed']
            and sha(root/'pilot/pred/lock.json') == result['predictions']
            and all(sha(ROOT/f) == pin for f,pin in reg['sources'].items()), 'pilot changed')
    require(sha(STORED/'summary.json') == spec['work'] and read(STORED/'summary.json')['passed']
            and sha(STORED/'lock.json') == read(STORED/'summary.json')['lock']
            and sha(STORED/'start.json') == read(STORED/'lock.json')['start']
            and all(sha(ROOT/f) == pin for f,pin in read(STORED/'start.json')['sources'].items()),
            'WORK channel changed')
    a = SimpleNamespace(out=root, pin=result['schedule'])
    require(trial.pilot.verify(a,reg,'pilot',None) == result['predictions'], 'missing camera lock')
    files = [Path(__file__), Path(camera.__file__), SPEC, trial.PLAN, trial.HOME/'summary.json',
             STORED/'summary.json', STORED/'start.json', STORED/'lock.json']
    pins = {p.relative_to(ROOT).as_posix():sha(p) for p in files}
    return dict(protocol=spec, sources=pins),trial.pilot.inventory(reg,'pilot'),lock['files']


def match(a, b):
    if type(a) is not type(b):
        return False
    if type(a) is dict:
        return a.keys() == b.keys() and all(match(a[k],b[k]) for k in a)
    if type(a) is list:
        return len(a) == len(b) and all(match(u,v) for u,v in zip(a,b))
    if type(a) is float:
        return abs(a-b) < 1.e-10
    return a == b


def comparison(call, role, inputs, original, first, fit):
    if not call['bound'] or call['late'] or call['ms'] > 200.:
        return 'unbound or late'
    obs = call['observation']
    digest = data.digest(inputs)
    if obs['digest'] != digest:
        return 'wrong bytes'
    if role == 'review':
        if obs['candidate'] or obs['head'] != 'unknown' or not match(obs,original['optical']):
            return 'review drift'
    else:
        ref = dict(work.observe(inputs,fit), bound=True, digest=digest)
        if not match(obs,ref):
            return 'geometry drift'
        if first:
            if obs['jaw'] != 'closed' or not obs['landmark'] or obs['landmark']['prefix'] != 0:
                return 'missing entry'
        elif obs['jaw'] != 'open' or obs['tip_m'] is None or any(
                obs[k] is not None for k in ('landmark','front_m','chart')):
            return 'unexpected open state'
    return None


def replay(root, out):
    start, groups, reference = setup(root)
    fit = local.constants()
    bg = data.dictionary(root/'dictionary')
    out.mkdir(exist_ok=False)
    write(out/'start.json',start)
    files, issues = {}, []
    times, digests = {role:[] for role in camera.VIEWS}, set()
    with work.channel(*fit) as work_cam, trial.optical.channel() as review_cam:
        host = camera.Session(work_cam,review_cam)
        for name,record in groups.items():
            folder = root/'pilot'/name
            meta = read(folder/'acquired.json')
            file = root/'pilot/pred'/(name+'.json')
            require(sha(file) == reference[name] and sha(folder/'camera.zip') == meta['camera'],
                    'changed source')
            earlier = read(file)
            output = {}
            with ZipFile(folder/'camera.zip') as frames:
                for slot, job in record['jobs'].items():
                    seq = data.Sequence(bg,job['seed'])
                    host.reset()
                    results = output[slot] = {}
                    for i,k in enumerate(data.SHOTS):
                        loc = slot+'/'+k
                        role = 'work' if i%2 == 0 else 'review'
                        original = earlier[slot][k[:-4]]
                        require(original['sha256'] == meta['frames'][loc], 'exposure changed')
                        inputs = seq.decode(frames.read(loc),k,original['sha256'])
                        rgb, z, valid = inputs
                        # Simulate the producer's row storage using the exact recorded color pixels.
                        flipped = np.ascontiguousarray(rgb[::-1])[::-1]
                        require(flipped.strides[0] < 0, 'wrong row order')
                        if host.failed:
                            call, issue = None,'blocked after earlier refusal'
                        else:
                            call = host.read(role,i,(flipped,z,valid))
                            times[role].append(call['ms'])
                            issue = comparison(call,role,inputs,original,i==0,fit)
                            if call['bound']:
                                digests.add(call['observation']['digest'])
                        results[k] = dict(sha256=original['sha256'], call=call, issue=issue)
                        if issue:
                            issues.append([name,slot,k,issue])
            dest = out/(name+'.json')
            write(dest,output)
            files[name] = sha(dest)
            print('sealed',name,flush=True)
    write(out/'lock.json',dict(start=sha(out/'start.json'),files=files))
    passed = len(digests)==320 and not issues and all(len(v)==160 for v in times.values())
    metrics = {r:local.timing(v) if v else None for r,v in times.items()}
    write(out/'summary.json',dict(lock=sha(out/'lock.json'),timing=metrics,digests=len(digests),issues=issues,
                                  passed=passed,posthoc=True,online=False,qualification=False,new_families=0))
    print('paired',passed,metrics,len(issues),issues[:3],sha(out/'summary.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    replay(args.root,args.out)
