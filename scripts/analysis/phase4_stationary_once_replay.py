"""Independent paired replay using strictly shutter-local optical computations."""
import argparse
from functools import partial
from pathlib import Path
from unittest.mock import patch

import phase4_stationary_native_replay as old
from phase4_stationary_native_replay import ROOT, read, sha, require, prior, sensor, summarize
import phase4_stationary_once as camera

ID = 'phase4_stationary_once_v1'
HOME = ROOT/'validation/task'/ID
SPEC = ROOT/'config/learn'/(ID+'.json')


def register(base):
    plan = read(SPEC)
    previous = old.register(base)
    report = read(old.HOME/'summary.json')
    evidence = read(old.HOME/'equivalence.json')
    require(plan['id']==ID and sha(old.HOME/'summary.json')==plan['rejected']
            and not report['measurement_passed'] and report['digests']==188
            and sha(old.HOME/'equivalence.json')==plan['equivalence'] and evidence['passed']
            and evidence['lock']==sha(old.HOME/'lock.json')==report['lock']
            and report['scores']==sha(old.HOME/'scores.json')
            and sha(old.HOME/'start.json')==read(old.HOME/'lock.json')['start']
            and read(old.HOME/'start.json')==previous,'changed native run')
    files = [SPEC,Path(__file__),Path(camera.__file__),Path(old.__file__),old.HOME/'summary.json',
             old.HOME/'equivalence.json',old.HOME/'lock.json',old.HOME/'scores.json']
    return dict(previous=previous,groups=previous['groups'],protocol=plan,
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in files})


def compare(first,second):
    require(first['pins']==second['pins'],'different input photographs')
    if first['issue'] is None:
        return 'unchanged' if (second['issue'] is None and first['result']==second['result']
                               and first['noise']==second['noise']) else 'changed'
    if first['issue']=='late':
        return 'previously_late' if second['issue'] is None else 'still_missing'
    return 'same_refusal' if first['issue']==second['issue'] else 'changed'


def equivalence(base,out,pin):
    start = prior.verify(base,out,pin)
    earlier = base/old.ID/'replay'
    lock = read(old.HOME/'lock.json')
    require(sha(earlier/'lock.json')==sha(old.HOME/'lock.json'),'old lock changed')
    results = {}
    for name in start['groups']:
        require(sha(earlier/(name+'.json'))==lock['files'][name],'changed native answers')
        before,after = read(earlier/(name+'.json')),read(out/(name+'.json'))
        groups = results[name] = []
        for a,b in zip(before,after,strict=True):
            require(a['family']==b['family'] and a['pair']==b['pair']
                    and list(a['shots'])==list(b['shots'])==prior.FRAMES,'changed sequence')
            groups.append([compare(a['shots'][k],b['shots'][k]) for k in prior.FRAMES])
    flat = [r for v in results.values() for group in v for r in group]
    counts = {key:flat.count(key) for key in sorted(set(flat))}
    passed = counts==dict(unchanged=188,same_refusal=48,previously_late=4)
    require(sha(out/'lock.json')==pin,'prediction changed')
    record = dict(lock=pin,previous=sha(old.HOME/'lock.json'),results=results,counts=counts,passed=passed)
    prior.write(out/'equivalence.json',record)
    print('equivalence',sha(out/'equivalence.json'),counts,passed,flush=True)


def run(action,base,out,pin=None):
    require(out.resolve()==(base/ID).resolve(),'wrong path')
    fast = partial(sensor.combine,merge=sensor.kernel(base/old.ID/'stationary.dll'))
    with patch.object(prior,'register',register),patch.object(prior.sensor,'combine',fast), \
            patch.object(prior.camera,'channel',camera.channel):
        if action=='predict':
            return prior.predict(base,out)
        if action=='score':
            equivalence(base,out,pin)
            return prior.score(base,out,pin)
        require(action=='verify','bad request')
        return prior.verify(base,out,pin)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('predict','score'))
    for key in ('base','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--pin')
    args = parser.parse_args()
    run(args.action,args.base,args.out,args.pin)
