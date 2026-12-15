"""Measure the projected optical path with IPC and the frozen training archive."""
import argparse
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

from phase4_medial_precision import ROOT,HOME,PLAN,SHOTS,check,read,sha,put,pilot
import phase4_projected_channel as sensor

SPEC = ROOT/'config/learn/phase4_projected_channel_v1.json'
PREVIOUS = ROOT/'validation/task/phase4_native_pixels_v1/report.json'
data = pilot.delta
pixels = sensor.pixels


def setup(root):
    model,previous,plan = read(SPEC),read(PREVIOUS),read(PLAN)
    folder = root/'train'
    summary = read(folder/'summary.json')
    check(sha(PLAN)==model['schedule']==summary['schedule'] and sha(PREVIOUS)==model['reference']
          and sha(folder/'summary.json')==sha(HOME/'train-summary.json')==model['training']==previous['training']
          and sha(folder/'pred/lock.json')==summary['predictions']
          and sha(folder/'finish.json')==summary['acquisition']
          and sha(Path(pixels.__file__))==previous['sensor'] and plan['numpy']==np.__version__
          and sha(Path(sensor.bridge.__file__))==model['bridge']
          and sha(Path(sensor.bridge.optics.__file__))==model['observer']
          and sensor.bridge.LIMIT_MS==200. and all(sha(ROOT/path)==h for path,h in plan['sources'].items()),
          'changed optical source')
    lock = read(folder/'pred/lock.json')
    start = read(folder/'pred/start.json')
    files = pilot.chain(SimpleNamespace(out=root,pin=model['schedule']),plan,'train',None)
    check(len(files)==48 and sha(folder/'pred/start.json')==lock['start']
          and files==start['files'] and list(files)==list(lock['files']) and start['model'] is None,
          'training split drift')
    meta = dict(spec=sha(SPEC),source=sha(Path(__file__)),worker=sha(Path(sensor.__file__)),
                training=model['training'],reference=model['reference'])
    return meta,pilot.inventory(plan,'train'),lock['files'],data.dictionary(root/'dictionary')


def direct(arrays,base):
    # Independent call outside the isolated pipeline. Reuse the frozen native sensor
    # directly, without calling the new adapter or passing a reference between readers.
    axis,regions = pixels.regions(*arrays)
    current = pixels.measure(axis,regions,'projected')
    pair = pixels.progress(current,base)
    return current,pair


def check_call(call,first,original,expected):
    item = call['result']
    issues = []
    if call['late'] or call['ms']>200.:
        issues.append('deadline')
    if not item['bound']:
        issues.append('refusal')
    if item['initial']!=first or item['digest']!=original['digest']:
        issues.append('binding')
    if (item['wall'],item['prefix'])!=(original['wall'],original['prefix']):
        issues.append('wall')
    if original['bound'] and item['features']!=original['features']:
        issues.append('contour')
    if (item['candidate'] or item['head']!='unknown'
            or item['decision']!=('UNCUT' if first and item['bound'] else 'UNKNOWN')):
        issues.append('unexpected decision')
    banks,mean = item.get('banks_mm'),item.get('mm')
    if first:
        if banks is not None or mean is not None or expected is not None:
            issues.append('baseline')
    elif (banks is None or len(banks)!=2 or mean is None or expected is None
          or not np.allclose([*banks,mean],[*expected,sum(expected)*.5],rtol=0,atol=1e-9)):
        issues.append('distance')
    return issues


def exercise(camera,frames):
    # Synthetic failures are outside the measured run and cannot replace a failed view.
    a,b,c = frames
    missing = b[0],np.zeros_like(b[1]),np.zeros_like(b[2])
    def probe(*images):
        camera.reset()
        calls = [camera.read(x) for x in images]
        return dict(bound=[q['result']['bound'] for q in calls],
                    late=sum(q['late'] for q in calls),
                    candidates=sum(q['result']['candidate'] for q in calls),
                    rejected=[q['result']['decision'] for q in calls if not q['result']['bound']])
    tests = dict(duplicate=probe(a,a,b),no_depth=probe(a,missing,c),no_reference=probe(b,a),reset=probe(a,b))
    want = dict(duplicate=[True,False,False],no_depth=[True,False,False],no_reference=[False,False],reset=[True,True])
    ok = all(r['bound']==want[k] and not r['late'] and not r['candidates'] and
             all(v=='UNKNOWN' for v in r['rejected']) for k,r in tests.items())
    return dict(passed=ok,checks=tests)


def timing(calls):
    times = np.array([r['ms'] for r in calls])
    check(len(times)>0 and np.isfinite(times).all() and times.min()>0,'invalid time')
    return dict(n=len(calls),bound=sum(c['result']['bound'] for c in calls),late=sum(c['late'] for c in calls),
                median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),
                p99_ms=float(np.percentile(times,99)),maximum_ms=float(times.max()))


def run(root,out):
    meta,groups,lock,bg = setup(root)
    out.mkdir(exist_ok=False)
    put(out/'start.json',meta)
    hashes,all_calls,issues,fixture = {},{k:[] for k in SHOTS},[],[]
    old_failures = []
    with sensor.channel() as camera:
        for name,entry in groups.items():
            folder = root/'train'/name
            archive = read(folder/'acquired.json')
            prior = folder.parent/'pred'/(name+'.json')
            check(sha(prior)==lock[name] and sha(folder/'camera.zip')==archive['camera'],'archive drift')
            old = read(prior)
            check(list(old)==list(entry['jobs']) and len(old)==8,'wrong sensor slots')
            results = {}
            with ZipFile(folder/'camera.zip') as zipped:
                for slot,job in entry['jobs'].items():
                    seq = data.Sequence(bg,job['seed'])
                    camera.reset()
                    previous = None
                    shotmap = results[slot] = {}
                    for frame in data.SHOTS:
                        key = frame[:-4]
                        if key not in SHOTS:
                            # Lens histories are independent. Keep the exact noise stream position.
                            seq.step(frame)
                            continue
                        location = slot+'/'+frame
                        orig = old[slot][key]
                        check(archive['frames'][location]==orig['sha256'],'unbound exposure')
                        arrays = seq.decode(zipped.read(location),frame,orig['sha256'])
                        if len(fixture)<3:
                            fixture.append(arrays)
                        call = camera.read(arrays)
                        current,expected = direct(arrays,previous)
                        if key==SHOTS[0]:
                            previous = current
                        problems = check_call(call,key==SHOTS[0],orig['optical'],expected)
                        ident = name+'/'+slot+'/'+key
                        if not orig['optical']['bound']:
                            old_failures.append(dict(key=ident,original=False,bound=call['result']['bound'],
                                                     banks_mm=call['result'].get('banks_mm')))
                        if problems:
                            issues.append(dict(key=ident,issues=problems))
                        all_calls[key].append(call)
                        shotmap[key] = dict(call,sha256=orig['sha256'],reference_mm=expected,issues=problems)
                    check(list(shotmap)==SHOTS,'missing frame')
            path = out/(name+'.json')
            put(path,results)
            hashes[name] = sha(path)
            print('checked',name,'issues',len(issues),flush=True)
        put(out/'lock.json',dict(start=sha(out/'start.json'),files=hashes))
        faults = exercise(camera,fixture)
    check(all(sha(out/(name+'.json'))==pin for name,pin in hashes.items())
          and all(len(v)==384 for v in all_calls.values()),'incomplete replay')
    calls = [shot for seq in all_calls.values() for shot in seq]
    total = timing(calls)
    summary = dict(**meta,lock=sha(out/'lock.json'),timing=total,
                   shots={key:timing(seq) for key,seq in all_calls.items()},
                   prior_refusals=old_failures,discrepancies=issues,interface=faults,
                   matched=not issues and faults['passed'],posthoc=True,model=False,
                   acquisition=False,qualification=False,online=False)
    put(out/'summary.json',summary)
    print('channel replay',sha(out/'summary.json'),summary['matched'],total,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args = parser.parse_args()
    run(args.root,args.out)
