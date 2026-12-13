"""Diagnose fixed global camera response on known P1 views only."""
import argparse
from pathlib import Path
import traceback

import numpy as np

import phase4_station_check as station
from phase4_station_check import ROOT, CUT, emit, load, sha, require, pf

PRIOR = ROOT/'validation/task/phase4_station_v1'
SPEC = ROOT/'config/learn/phase4_wide_exposure_v1.json'


def curves(spec):
    base = np.arange(256)
    for k in ('gain','gamma'):
        for g in spec[k]:
            values = base*g if k == 'gain' else 255*(base/255.)**g
            yield f'{k}_{g}',np.clip(np.rint(values),0,255).astype(np.uint8)


def run(root,out):
    spec = load(SPEC)
    reg = load(PRIOR/'registration.json')
    require(sha(PRIOR/'summary.json') == spec['prior']
            and sha(PRIOR/'read.json') == load(PRIOR/'summary.json')['sha256']
            and sha(PRIOR/'registration.json') == load(PRIOR/'read.json')['registration_sha256']
            and sha(root/'registration.json') == reg['registration_sha256']
            and all(sha(ROOT/f) == pin for f,pin in reg['sources'].items())
            and spec['view'] == 0 and load(pf.TH)['threshold'] == CUT, 'unbound diagnostic')
    out.mkdir(parents=True,exist_ok=False)
    emit(out/'registration.json', dict(protocol=spec,prior_registration=sha(PRIOR/'registration.json'),
                                     sources={p.relative_to(ROOT).as_posix():sha(p)
                                              for p in (SPEC,Path(__file__))}))
    report = dict(registration_sha256=sha(out/'registration.json'),rows={})
    try:
        with pf.run.__globals__['channel']() as p:
            for mode in spec['modes']:
                for name,rec in reg['ledger'].items():
                    series = station.packets(root/name/'station', rec['views'],spec['view'], mode)
                    for curve,lut in curves(spec):
                        shots = [(f,lut[rgb],z) for f,rgb,z in series]
                        bucket = report['rows'].setdefault(mode+'_'+curve,{})
                        bucket[name] = pf.old.pair(p,shots,CUT)
    except Exception:
        report['error'] = traceback.format_exc()
        raise
    finally:
        emit(out/'read.json',report)
    probes = load(root/'registration.json')['probes']
    scores = {k:station.stats(v,probes) for k,v in report['rows'].items()}
    emit(out/'summary.json',dict(read_sha256=sha(out/'read.json'),scores=scores,new_samples=0))
    for key,r in scores.items():
        print(key,r['refs'],r['below'],r['clean_targets'],r['partial_targets'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    run(args.root,args.out)
