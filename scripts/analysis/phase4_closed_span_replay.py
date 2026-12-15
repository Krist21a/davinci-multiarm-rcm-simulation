"""Joint replay of six closed WORK archives. No controls or active batch inputs."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_closed_span_fit as fit
from phase4_closed_span_fit import ROOT, HOME, read, write, sha, require, prior, archive, legacy, transfer
import phase4_closed_span_channel as camera

earlier = fit.previous.earlier
INITIAL = [prior.off,*prior.PILOTS]
KEY = '000_work'


def sources():
    camera.calibration()
    result = read(HOME/'fit.json')
    require(result['start']==sha(HOME/'start.json') and read(HOME/'start.json')==fit.registration()
            and all(len(v)==8 and all(x['ok'] and x['error_mm']<.05 for x in v)
                    for v in result['checks'].values()),'unverified calibration')
    files = [Path(__file__),Path(camera.__file__),HOME/'fit.json',HOME/'start.json',
             Path(prior.__file__),Path(transfer.__file__),Path(legacy.__file__),Path(archive.__file__)]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in files}


def registration(base,views):
    originals,groups = earlier.registration(base,views)
    extra = transfer.inventory(base)
    require(originals==read(transfer.CLOSED/'start.json') and extra==read(transfer.HOME/'start.json'),
            'changed histories')
    return dict(sources=sources(),originals=sha(transfer.CLOSED/'start.json'),
                extra=sha(transfer.HOME/'start.json'),studies=list(extra['groups'])),groups


def predict(base,views,out):
    start,_ = registration(base,views)
    out.mkdir(exist_ok=False)
    write(out/'start.json',start)
    with patch.object(prior,'registration',earlier.registration),patch.object(
            prior.camera,'channel',camera.channel):
        prior.predict(base,views,out/'initial')
    files = {}
    with camera.channel(*archive.constants()) as reader:
        for name in start['studies']:
            photos = read(transfer.HOME.parent/name/'start.json')['sensors']
            records = {}
            for family in transfer.FAMILIES:
                for slot in transfer.SLOTS:
                    reader.reset()
                    pin = photos[family][slot+'/'+KEY]
                    image = transfer.native.exposure(base/name/family/slot/(KEY+'.npz'),pin)
                    records[family+'/'+slot] = prior.exposure(reader,image,pin)
            dest = out/(name+'.json')
            write(dest,records)
            files[name] = sha(dest)
            print('sealed',name,flush=True)
    write(out/'lock.json',dict(start=sha(out/'start.json'),initial=sha(out/'initial'/'lock.json'),files=files))
    print('joint',sha(out/'lock.json'),flush=True)


def verify(base,views,out,pin):
    start,groups = registration(base,views)
    lock = read(out/'lock.json')
    require(sha(out/'lock.json')==pin and read(out/'start.json')==start and lock['start']==sha(out/'start.json')
            and list(lock['files'])==start['studies']
            and all(sha(out/(k+'.json'))==v for k,v in lock['files'].items()),'missing joint lock')
    with patch.object(prior,'registration',earlier.registration):
        require(prior.verify(base,views,out/'initial',lock['initial'])==groups,'changed pilot setup')
    return start,groups


def probes(base,name,calls):
    old = transfer.HOME.parent/name
    pins = read(old/'start.json')['sensors']
    groups = read(old/'summary.json')['groups']
    require(list(calls)==[n+'/'+s for n in transfer.FAMILIES for s in transfer.SLOTS],
            'missing history')
    for family,history in zip(transfer.FAMILIES,groups,strict=True):
        folder = base/name/family
        require(history['acquired']==sha(folder/'acquired.json'),'changed family')
        episodes = {e['name']:e for e in history['episodes']}
        for slot in transfer.SLOTS:
            path = folder/slot
            identity = family+'/'+slot
            rec = calls[identity]
            job = episodes[slot]
            require(rec['sha256']==pins[family][slot+'/'+KEY] and sha(path/'run.json')==job['run_sha256']
                    and sha(path/'result.json')==job['result_sha256']
                    and sha(path/'support.npz')==read(path/'result.json')['support_sha256'],'changed probe')
            log = read(path/'run.json')
            jaw,tcp,nodes,side = legacy.labels(path,log,KEY,rec['sha256'])
            baseline = archive.damage.DamageBaseline(side['edges'])
            require(jaw=='closed' and transfer.physical.endpoint(baseline.score(side['edges']))==('UNCUT',0),
                    'wrong initial posture')
            with np.load(path/'support.npz',allow_pickle=False) as raw:
                axes = np.stack([raw['u'],raw['v']])
            yield identity,KEY,rec,tcp,nodes,axes@np.array(log['captures'][KEY]['cam_R']),0

def evaluate(group,records,seen):
    items = []
    for data in records:
        obs = data[2]['result']
        row = earlier.surface.measure(*data)
        if obs['bound']:
            require(obs['digest'] not in seen,'nonunique frame')
            seen.add(obs['digest'])
            if row['correct']:
                extra = obs['profile']['extension']
                require(extra['rows']>=10 and extra['pixels']>=400 and extra['rms_mm']<.22,'bad support')
                row.update(extension=extra,distal_mm=archive.distance(obs['profile']['distal_m'],data[3]))
        items.append(row)
    return items,prior.summary(items,64 if group==prior.off else 32)


def score(base,views,out,pin):
    start,groups = verify(base,views,out,pin)
    rows,stats,seen = {},{},set()
    for name in [*INITIAL,*start['studies']]:
        if name in INITIAL:
            calls = read(out/'initial'/(name+'.json'))
            records = (prior.off_axis(views,calls) if name==prior.off
                       else prior.entries(base/name,groups[name],calls))
        else:
            records = probes(base,name,read(out/(name+'.json')))
        rows[name],stats[name] = evaluate(name,records,seen)
        print(name,stats[name]['correct'],{k:(s['within'],s['maximum'])
              for k,s in stats[name]['errors'].items() if k!='rough'},flush=True)
    require(sum(len(v) for v in rows.values())==224 and sha(out/'lock.json')==pin,'missing cases')
    checks = {k:all(s['errors'][k]['passed'] for s in stats.values()) for k in ('tip','target','vector')}
    write(out/'scores.json',rows)
    report = dict(lock=pin,scores=sha(out/'scores.json'),groups=stats,digests=len(seen),checks=checks,
                  passed=all(checks.values()) and len(seen)==224,posthoc=True,new_families=0,
                  online=False,qualification=False,closure_authority=False)
    write(out/'summary.json',report)
    print('summary',sha(out/'summary.json'),report['passed'],len(seen),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('predict','score'))
    for key in ('base','views','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--pin')
    args = parser.parse_args()
    if args.action=='predict':
        predict(args.base,args.views,args.out)
    else:
        score(args.base,args.views,args.out,args.pin)
