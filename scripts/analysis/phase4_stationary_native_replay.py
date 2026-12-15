"""Check identical paired inputs and independent physical errors under the same deadline."""
import argparse
from functools import partial
from pathlib import Path
from unittest.mock import patch

import phase4_stationary_far_replay as previous
from phase4_stationary_far_replay import ROOT, read, sha, require, prior, summarize
import phase4_stationary_native as sensor

ID = 'phase4_stationary_native_v1'
HOME = ROOT/'validation/task'/ID
SPEC = ROOT/'config/learn'/(ID+'.json')
SOURCE = ROOT/'src/vision/phase4_stationary.c'


def register(base):
    plan = read(SPEC)
    old = previous.register(base)
    result = read(previous.HOME/'summary.json')
    require(plan['id']==ID and sha(SOURCE)==plan['source'] and sensor.PIN==plan['kernel']
            and plan['failed']==sha(previous.HOME/'summary.json') and not result['measurement_passed']
            and result['scores']==sha(previous.HOME/'scores.json') and result['lock']==sha(previous.HOME/'lock.json')
            and read(previous.HOME/'start.json')==old
            and sha(previous.HOME/'start.json')==read(previous.HOME/'lock.json')['start'],
            'unregistered kernel or history')
    files = [SPEC,SOURCE,Path(__file__),Path(sensor.__file__),previous.HOME/'summary.json',
             previous.HOME/'scores.json',previous.HOME/'lock.json',previous.HOME/'start.json']
    return dict(previous=old,groups=old['groups'],protocol=plan,
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in files})


def equivalence(inputs,call,fast):
    def outcome(run):
        try:
            return None,run(*inputs)
        except sensor.Incompatible as exc:
            return str(exc),None
    reason,ref = outcome(previous.sensor.combine)
    why,measured = outcome(fast)
    if reason is not None or why is not None:
        return dict(ok=reason==why==call['issue'],refusal=reason)
    arrays,metrics = ref
    other,observed = measured
    pixel_match = all(a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()
                      for a,b in zip(arrays,other,strict=True))
    digest = prior.camera.work.bridge.optics.fingerprint(arrays)
    bound = call['issue'] is not None or (call['result']['digest']==digest and call['noise']==metrics)
    return dict(ok=pixel_match and metrics==observed and bound,digest=digest)


def check_all(base,out,pin,fast):
    start = prior.verify(base,out,pin)
    results = {}
    for name in start['groups']:
        groups = read(out/(name+'.json'))
        pins = read(prior.REF.parent.parent/name/'start.json')['sensors']
        items = results[name] = []
        for (family,left,right),g in zip(prior.UNITS,groups,strict=True):
            require(g['family']==family and g['pair']==[left,right] and list(g['shots'])==prior.FRAMES,
                    'unexpected history')
            for key,call in g['shots'].items():
                paths = [p+'/'+key for p in (left,right)]
                require(call['pins']==[pins[family][p] for p in paths],'changed exposure')
                inputs = [prior.native.exposure(base/name/family/(p+'.npz'),h)
                          for p,h in zip(paths,call['pins'],strict=True)]
                items.append(equivalence(inputs,call,fast))
        print('compared',name,len(items),sum(x['ok'] for x in items),flush=True)
    require(sha(out/'lock.json')==pin,'changed predictions')
    flat = sum(results.values(),[])
    record = dict(lock=pin,results=results,passed=(len(flat)==240 and all(x['ok'] for x in flat)))
    prior.write(out/'equivalence.json',record)
    print('equivalence',sha(out/'equivalence.json'),record['passed'],flush=True)


def run(action,base,out,pin=None):
    require(out.resolve()==(base/ID/'replay').resolve(),'wrong path')
    fast = partial(sensor.combine,merge=sensor.kernel(out.parent/'stationary.dll'))
    with patch.object(prior,'register',register),patch.object(prior.sensor,'combine',fast):
        if action=='predict':
            return prior.predict(base,out)
        if action=='score':
            return prior.score(base,out,pin)
        if action=='compare':
            return check_all(base,out,pin,fast)
        require(action=='verify','bad request')
        return prior.verify(base,out,pin)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('predict','score','compare'))
    for key in ('base','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--pin')
    args = parser.parse_args()
    run(args.action,args.base,args.out,args.pin)
