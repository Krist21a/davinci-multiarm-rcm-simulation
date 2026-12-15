"""Joint temporal transfer of the supported end and open material observers."""
import argparse
from pathlib import Path
from unittest.mock import patch

import phase4_closed_arc_replay as arc
import phase4_position_transfer as baseline
from phase4_position_transfer import ROOT, read, sha, require
import phase4_arc_metrology as camera

ID = 'phase4_arc_transfer_v1'
HOME = ROOT/'validation/task'/ID
SPEC = ROOT/'config/learn'/(ID+'.json')
CLOSED = arc.HOME/'replay'
ORIGINAL = baseline.inventory
EPISODE = baseline.episode


def inventory(base):
    old = ORIGINAL(base)
    plan = read(SPEC)
    require(plan['id']==ID and old==read(baseline.HOME/'start.json') and
            read(CLOSED/'start.json')['sources']==arc.sources(),'changed registration')
    for home,pin,passed in [(baseline.HOME,plan['failed'],False),(CLOSED,plan['arc'],True)]:
        result = read(home/'summary.json')
        require(pin==sha(home/'summary.json') and result['passed'] is passed
                and sha(home/'lock.json')==result['lock'] and sha(home/'scores.json')==result['scores']
                and sha(home/'start.json')==read(home/'lock.json')['start'],'changed history')
    files = [SPEC,Path(__file__),Path(camera.__file__),Path(arc.__file__),Path(baseline.__file__),
             baseline.HOME/'summary.json',CLOSED/'summary.json']
    return dict(previous=old,groups=old['groups'],protocol=plan,
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in files})


def compare(rows,calls,closed,previous):
    for row,old in zip(rows,previous,strict=True):
        key = row['key']
        require(key==old['key'] and row['role']==old['role'],'mismatched order')
        if 'errors_mm' not in row:
            continue
        if row['role']=='closed':
            observed = calls[key]['result']['profile']['cap']
            expected = {k:closed[k+'_mm'] for k in ('tip','target','vector')}
            row['cap'] = observed
            row['ok'] &= observed['columns']==19 and observed['rms_px']<.60 and 1<=observed['iterations']<=8
        else:
            expected = old['errors_mm']
        require(set(expected)==set(row['errors_mm']),'inconsistent scores')
        row['change_mm'] = max(abs(x-expected[k]) for k,x in row['errors_mm'].items())
        row['ok'] &= row['change_mm']<=1.e-7
    return rows


def run(mode,base,out,pin=None):
    with patch.object(baseline,'inventory',inventory),patch.object(baseline.optics,'channel',camera.channel):
        if mode=='predict':
            return baseline.predict(base,out)
        start = baseline.verify(base,out,pin)
        if mode=='verify':
            return start
        require(mode=='score','unexpected operation')
        entries = read(CLOSED/'scores.json')
        previous = read(baseline.HOME/'scores.json')
        index = {name:{x['slot']:x for x in entries[name]} for name in start['groups']}
        require(all(len(v)==32 for v in index.values()),'missing closed entries')

        def episode(root,slot,meta,job,calls,*args):
            rows = EPISODE(root,slot,meta,job,calls,*args)
            name,identity = root.parent.name,root.name+'/'+slot
            return compare(rows,calls,index[name][identity],previous[name][identity])

        with patch.object(baseline,'episode',episode):
            baseline.score(base,out,pin)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('predict','score'))
    for key in ('base','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--pin')
    args = parser.parse_args()
    run(args.action,args.base,args.out,args.pin)
