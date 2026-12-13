"""Role-invariant wide camera checks on known P1 replays, no sensor fusion."""
import argparse
from pathlib import Path
import traceback

import phase4_range_check as limits
from phase4_range_check import load,sha,require,pf,station,ROOT,emit,CUT


def execute(root,receipt,out):
    contrast = load(receipt/'contrast.json')
    proof = load(receipt/'summary.json')
    require(contrast['matched'] and sha(receipt/'summary.json')==contrast['scores']
            and proof['lock']==sha(receipt/'lock.json') and not proof['passed']
            and load(receipt/'lock.json')['registration']==sha(receipt/'registration.json')
            and load(receipt/'registration.json')['inputs']==sha(root/'registration.json')
            and load(pf.TH)['threshold']==CUT,'changed controls')
    out.mkdir(parents=True,exist_ok=False)
    src = [Path(__file__),Path(limits.__file__),Path(station.__file__),pf.TH,*pf.SRC]
    emit(out/'registration.json',dict(prior=sha(receipt/'contrast.json'),
         sources={f.relative_to(ROOT).as_posix():sha(f) for f in src},
         scope='Known primary stock controls. Compare full-range active depth and short range active '
               'and stereo with sensor model fixed for all five shots. Short range 150 mm is the shortest '
               'previous range. No fill, depth fusion, changing valid values or changing model. Same '
               '4/12/2 reference/below/clean criterion with 200 ms limit. Not eligible for control.'))
    report = dict(registration=sha(out/'registration.json'),rows={})
    try:
        with pf.run.__globals__['channel']() as p:
            for name,rec in proof['cases'].items():
                d = root/name
                require(sha(d/'run.json')==rec['run_sha256'],'unbound sensors')
                views = load(d/'run.json')['wide']
                for mode,far in [('native_independent',.3),('native_independent',.15),
                                 ('original_correlated_dropout',.15)]:
                    series = station.packets(d,views,0,mode)
                    results = report['rows'].setdefault(f'{mode}_{far}',{})
                    results[name] = pf.old.pair(p,list(limits.frames(series,far)),CUT)
    except Exception:
        report['error'] = traceback.format_exc()
        raise
    finally:
        emit(out/'read.json',report)
    probes = load(root/'registration.json')['probes']
    require(all(c['actual']==('PARTIAL' if probes[n]['offset_mm']==.5 else 'FULL')
                for n,c in proof['cases'].items()),'unmatched contrast')
    scores = {k:station.stats(v,probes) for k,v in report['rows'].items()}
    emit(out/'summary.json',dict(read_sha256=sha(out/'read.json'),scores=scores,new_samples=0))
    print(scores)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('receipt',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    execute(a.root,a.receipt,a.out)
