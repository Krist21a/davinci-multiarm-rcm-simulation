"""Audit the lower contour on all 224 closed images under the prior joint lock rules."""
import argparse
from pathlib import Path
from unittest.mock import patch

import phase4_closed_cap_fit as fit
from phase4_closed_cap_fit import ROOT, HOME, read, sha, require, prior, archive, history
import phase4_closed_cap_channel as camera

ORIGINAL = history.registration


def sources():
    camera.calibration()
    result = read(HOME/'fit.json')
    require(result['start']==sha(HOME/'start.json') and read(HOME/'start.json')==fit.registration()
            and list(result['checks'])==['fit_0','fit_1']
            and all(len(v)==8 and all(x['ok'] and x['error_mm']<.05 for x in v)
                    for v in result['checks'].values()),'unverified calibration')
    files = [Path(__file__),Path(camera.__file__),HOME/'fit.json',HOME/'start.json',Path(history.__file__)]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in files}


def registration(base,views):
    start,groups = ORIGINAL(base,views)
    require(start==read(fit.FAILED/'start.json'),'changed transfer histories')
    return dict(previous=start,sources=sources(),studies=start['studies']),groups


def evaluate(group,records,seen):
    items = []
    for data in records:
        obs = data[2]['result']
        row = history.earlier.surface.measure(*data)
        if obs['bound']:
            require(obs['digest'] not in seen,'duplicate image')
            seen.add(obs['digest'])
            if row['correct']:
                extra = obs['profile']['cap']
                require(extra['columns']==19 and extra['rms_px']<.60 and 1<=extra['iterations']<=8,
                        'invalid contour')
                row.update(cap=extra,distal_mm=archive.distance(obs['profile']['distal_m'],data[3]))
        items.append(row)
    return items,prior.summary(items,64 if group==prior.off else 32)


def replay(action,base,views,out,pin=None):
    with patch.multiple(history,registration=registration,evaluate=evaluate), \
            patch.object(history.camera,'channel',camera.channel):
        if action=='predict':
            history.predict(base,views,out)
        elif action=='score':
            history.score(base,views,out,pin)
        else:
            require(action=='verify','unknown operation')
            return history.verify(base,views,out,pin)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('predict','score'))
    for key in ('base','views','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--pin')
    args = parser.parse_args()
    replay(args.action,args.base,args.views,args.out,args.pin)
