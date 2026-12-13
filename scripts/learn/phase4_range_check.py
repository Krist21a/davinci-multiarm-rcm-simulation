"""Read-only camera-range diagnostic. Use only already noisy known P1 sensor packets."""
import argparse
from pathlib import Path
import traceback

import numpy as np

import phase4_station_check as station
from phase4_station_check import ROOT, CUT,load,emit,require,sha,pf

PRIOR = ROOT/'validation/task/phase4_station_v1'
TILT = ROOT/'validation/task/phase4_tilt_transfer_v1/summary.json'
RANGES = [.15,.18,.21,.24,.27,.30]


def frames(series, far):
    for f,rgb,z in series:
        masked = z.copy()
        masked[masked>far] = 0
        require(np.array_equal(z[z<=far],masked[z<=far]) and np.all(masked<=far),
                'short-range depth changed')
        yield dict(f,K=f['K'][:3]+[far]),rgb,masked


def run(root,out):
    reg = load(PRIOR/'registration.json')
    require(sha(PRIOR/'summary.json')=='fb26075991cf1d75f7bb22612d86851b64941f8f395fc320c7908d9af6dd21bb'
            and sha(PRIOR/'read.json')==load(PRIOR/'summary.json')['sha256']
            and sha(PRIOR/'registration.json')==load(PRIOR/'read.json')['registration_sha256']
            and sha(root/'registration.json')==reg['registration_sha256']
            and sha(TILT)=='9b5138b358f64729f7f0ed005195829581de2ede560e23d9b170c1ca30a81362'
            and not load(TILT)['passed'] and load(pf.TH)['threshold']==CUT,'unverified source')
    out.mkdir(parents=True,exist_ok=False)
    files = [Path(__file__), Path(station.__file__), ROOT/'scripts/learn/phase4_wide_check.py',pf.TH,*pf.SRC]
    emit(out/'registration.json',dict(registration=sha(PRIOR/'registration.json'), ranges_m=RANGES,
         sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
         scope='Six fixed maximum ranges on known P1 stock primary exposures. Identical active reference '
               'and stereo post-bite policy as tilted primary, unchanged frozen inference and thresholds. '
               'Discard only already noisy depths beyond range, never fill invalid pixels, move any surface '
               'or change RGB. Keep both jaws and sheet within all ranges. Report single-setting counts. '
               '4 refs, 12 below, 2 clean targets and <=200 ms or no suitable hypothesis. No motion, '
               'qualification, independent families or pooling.'))
    report = dict(registration=sha(out/'registration.json'),rows={})
    try:
        with pf.run.__globals__['channel']() as channel:
            for name,rec in reg['ledger'].items():
                d = root/name/'station'
                inputs = station.packets(d,rec['views'],0,'original_correlated_dropout')
                inputs[0] = station.packets(d,rec['views'][:1],0,'native_independent')[0]
                for far in RANGES:
                    bucket = report['rows'].setdefault(str(far),{})
                    bucket[name] = pf.old.pair(channel,list(frames(inputs,far)),CUT)
    except Exception:
        report['error'] = traceback.format_exc()
        raise
    finally:
        emit(out/'read.json',report)
    probes = load(root/'registration.json')['probes']
    scores = {k:station.stats(v,probes) for k,v in report['rows'].items()}
    emit(out/'summary.json',dict(sha256=sha(out/'read.json'),scores=scores,new_samples=0))
    for k,r in scores.items():
        print(k,r['refs'],r['below'],r['clean_targets'],r['partial_targets'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    run(args.root,args.out)
