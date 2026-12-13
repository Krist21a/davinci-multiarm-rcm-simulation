"""Lock first-shot wide and narrow diagnostics before independent native edge scoring."""
import argparse
from pathlib import Path
from time import perf_counter_ns
import traceback

import numpy as np

import phase4_station_check as station
from phase4_station_check import ROOT,CUT,load,sha,require,emit,pf
import run_phase4_tilt_transfer as live
import verify_phase4_plain_pairs as score


def registration(root,build):
    reg = load(root/'registration.json')
    require(reg==live.registration(build) and load(pf.TH)['threshold']==CUT,'inputs changed')
    files = [Path(__file__),Path(station.__file__),ROOT/'scripts/learn/phase4_wide_check.py',
             Path(score.__file__),Path(score.audit.__file__),pf.TH,*pf.SRC]
    return dict(inputs=sha(root/'registration.json'),spec=reg['transfer_optics'],
                narrow=score.lock.register(), sources={p.relative_to(ROOT).as_posix():sha(p) for p in files})


def narrow(d):
    result, ref = {}, None
    for k in score.KEYS:
        path = d/(k+'.npz')
        if not path.exists():
            break
        with np.load(path,allow_pickle=False) as z:
            require(z.files==['rgb','depth','valid'],'unexpected channels')
            inputs = [z[p] for p in z.files]
        start = perf_counter_ns()
        response = (score.lock.reader.read(*inputs,ref) if k.endswith('review')
                    else score.lock.work.work(*inputs))
        elapsed = (perf_counter_ns()-start)*1e-6
        if k=='001_review':
            ref = response
        result[k] = dict(sha256=sha(path),ms=elapsed,result=response)
    return result


def predict(root,build,out):
    reg = registration(root,build)
    out.mkdir(parents=True,exist_ok=False)
    emit(out/'registration.json',reg)
    pred = dict(registration=sha(out/'registration.json'),rows={})
    try:
        with pf.run.__globals__['channel']() as channel:
            for d in sorted(root.glob('probe_*')):
                run = load(d/'run.json')
                frames = run.get('wide',[])
                item = pred['rows'][d.name] = dict(shutters=len(frames),run_sha256=sha(d/'run.json'))
                require([x['key'] for x in frames]==score.KEYS[1::2][:len(frames)],'unscheduled shutter')
                for branch in ('primary','control'):
                    first, later = reg['spec'][branch]
                    shots = []
                    for i,frame in enumerate(frames):
                        f,rgb,z = station.packets(d,[frame],0,first if i==0 else later)[0]
                        require(np.allclose(f['R'],frames[0]['views'][0]['R'],atol=1e-7,rtol=0)
                                and np.allclose(f['t'],frames[0]['views'][0]['t'],atol=1e-7,rtol=0)
                                and f['K']==frames[0]['views'][0]['K'],'station skew')
                        f.update(tick=i+1,serial=2*i+1)
                        shots.append((f,rgb,z))
                    item[branch] = pf.old.pair(channel,shots,CUT) if shots else []
                item['narrow'] = narrow(d)
    except Exception:
        pred['error'] = traceback.format_exc()
        raise
    finally:
        emit(out/'read.json',pred)
    emit(out/'lock.json',dict(predictions=sha(out/'read.json'),registration=sha(out/'registration.json')))


def inspect(root,build,out):
    require(load(out/'lock.json')==dict(predictions=sha(out/'read.json'),registration=sha(out/'registration.json'))
            and load(out/'registration.json')==registration(root,build),'unsealed inputs')
    reg = load(root/'registration.json')
    pred = load(out/'read.json')
    rows = pred['rows']
    require(list(rows)==list(reg['probes']) and 'error' not in pred,'incomplete binding')
    report = dict(lock=sha(out/'lock.json'),cases={},independent_families=0,passed=False)
    physical = {}
    for name,item in rows.items():
        d = root/name
        require(sha(d/'run.json')==item['run_sha256'],'changed views')
        result = score.inspect(d,reg,item['narrow'],score.reference_model())
        case = report['cases'][name] = {k:v for k,v in result.items() if k not in ('blade_commands','work')}
        case['narrow_p1_passed'] = case.pop('passed')
        if result['outcome']!='completed':
            continue
        require(item['shutters']==5,'missing shutter')
        physical[name] = result['actual']
        case['reference'] = {k:item[k][0]['committed'] for k in ('primary','control')}
    report['scores'] = {}
    for branch in ('primary','control'):
        calls = [r for x in rows.values() for r in x[branch]]
        targets = {n for n,x in rows.items() if len(x[branch])==5 and x[branch][-1]['reply']['action']=='TARGET_CERT'}
        refs = sum(x[branch][0]['committed'] for x in rows.values() if x[branch])
        below = sum(r['reply']['action']=='BELOW_CERT' for x in rows.values() for r in x[branch][1:4])
        worst = max((r['elapsed_ms'] for r in calls),default=None)
        clean = {k for k,v in physical.items() if v=='FULL'}
        partial = {k for k,v in physical.items() if v=='PARTIAL'}
        report['scores'][branch] = dict(references=refs,below=below,worst_ms=worst,calls=len(calls),
            clean_target=len(clean & targets),partial_target=len(partial & targets),
            clean=len(clean),partial=len(partial),
            usable=refs==4 and below==12 and len(clean & targets)==len(clean)==len(partial)==2
                   and len(calls)==20 and worst<=200)
    report['passed'] = report['scores']['primary']['usable']
    emit(out/'summary.json',report)
    print(report['scores'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('predict','inspect'))
    parser.add_argument('root',type=Path)
    parser.add_argument('build',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    a = parser.parse_args()
    (predict if a.stage=='predict' else inspect)(a.root,a.build,a.out)
