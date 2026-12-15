"""Closed WORK replay and an independent same-exposure material audit. No motion."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np

import phase4_closed_profile_fit as fit
from phase4_closed_profile_fit import FRAMES, HOME, ROOT, read, sha, require, write, archive, legacy
import phase4_closed_channel as camera

FIT = '7f2a91682d5f76d70cc37a6cf5d37485aed25f583dbcaaf67a22a59a04578c1f'
off = 'off_axis'
history = fit.opened.earlier.old
pilot = history.previous
PILOTS = tuple(history.PILOTS)
MECHANICAL = ROOT/'config/task/bilateral_cut_v1.json'


def registration(base,views):
    pins = read(HOME/'fit.json')
    require(sha(HOME/'fit.json')==FIT and sha(HOME/'start.json')==pins['start']
            and read(HOME/'start.json')==fit.registration()
            and pins['profile']==sha(HOME/'profile.json')==camera.PIN, 'changed profile')
    sources = [Path(__file__),Path(camera.__file__),Path(pilot.packets.camera.__file__),
               Path(history.__file__),Path(pilot.__file__),MECHANICAL,HOME/'fit.json',
               HOME/'profile.json',HOME/'start.json']
    groups,prior = {},{}
    for name in PILOTS:
        reg,groups[name],_ = history.setup(base/name)
        prior[name] = reg
    require(read(MECHANICAL)['aim_before_diagonal_mm']==.1, 'unexpected material offset')
    return dict(fit=FIT,sources={p.relative_to(ROOT).as_posix():sha(p) for p in sources},
                off_axis=archive.setup(views),pilots=prior),groups


def exposure(reader,inputs,pin):
    rgb,depth,mask = inputs
    packed = np.ascontiguousarray(rgb[::-1])[::-1],depth,mask
    t = perf_counter_ns()
    call = reader.read(pilot.packets.camera.packet('work',packed))
    elapsed = (perf_counter_ns()-t)*1.e-6
    obs = call['result']
    if elapsed>200.:
        reader.fault = True
        obs = camera.work.unknown(obs['digest'])
    if obs['bound']:
        require(obs['digest']==pilot.data.digest(inputs),'unbound camera bytes')
    return dict(sha256=pin,ms=elapsed,result=obs)


def predict(base,views,out):
    start,groups = registration(base,views)
    out.mkdir(exist_ok=False)
    write(out/'start.json',start)
    stored = read(archive.PROOF/'predictions.json')
    files = {}
    with camera.channel(*archive.constants()) as reader:
        results = {}
        for slot,records in stored.items():
            reader.reset()
            frames = results[slot] = {}
            for key in FRAMES:
                path = views/slot/(key+'.npz')
                digest = sha(path)
                require(digest==records[key]['sha256'],'changed closed view')
                frames[key] = exposure(reader,legacy.sensor(path),digest)
        dest = out/(off+'.json')
        write(dest,results)
        files[off] = sha(dest)
        print('sealed',off,flush=True)
        for name,families in groups.items():
            bg = pilot.data.dictionary(base/name/'dictionary')
            results = {}
            for family,group in families.items():
                folder = base/name/'pilot'/family
                index = read(folder/'acquired.json')
                require(sha(folder/'camera.zip')==index['camera'],'camera drift')
                with ZipFile(folder/'camera.zip') as z:
                    for slot,job in group['jobs'].items():
                        reader.reset()
                        seq = pilot.data.Sequence(bg,job['seed'])
                        key = pilot.data.SHOTS[0]
                        path = slot+'/'+key
                        digest = index['frames'][path]
                        image = seq.decode(z.read(path),key,digest)
                        results[family+'/'+slot] = {key[:-4]:exposure(reader,image,digest)}
            dest = out/(name+'.json')
            write(dest,results)
            files[name] = sha(dest)
            print('sealed',name,flush=True)
    write(out/'lock.json',dict(start=sha(out/'start.json'),files=files))
    print('lock',sha(out/'lock.json'),flush=True)


def verify(base,views,out,pin):
    start,groups = registration(base,views)
    lock = read(out/'lock.json')
    require(sha(out/'lock.json')==pin and read(out/'start.json')==start
            and sha(out/'start.json')==lock['start'] and list(lock['files'])==[off,*PILOTS]
            and all(sha(out/(k+'.json'))==v for k,v in lock['files'].items()),'changed prediction')
    return groups


def off_axis(views,calls):
    records = read(archive.PROOF/'summary.json')['slots']
    require(list(calls)==[rec['name'] for rec in records] and len(calls)==8,'missing trial')
    for rec in records:
        slot = rec['name']
        folder = views/slot
        require(sha(folder/'run.json')==rec['run_sha256'] and sha(folder/'result.json')==rec['result_sha256']
                and sha(folder/'support.npz')==read(folder/'result.json')['support_sha256']
                and list(calls[slot])==FRAMES,'missing off-axis observations')
        log = read(folder/'run.json')
        with np.load(folder/'support.npz',allow_pickle=False) as support:
            axes = np.stack([support['u'],support['v']])
        for i,key in enumerate(FRAMES):
            rec = calls[slot][key]
            jaw,tcp,nodes,side = legacy.labels(folder,log,key,rec['sha256'])
            if i==0:
                baseline = archive.damage.DamageBaseline(side['edges'])
            prefix = (0,3,5,7)[i//2]
            require(jaw=='closed' and archive.damage.exact_endpoint(baseline.score(side['edges']),prefix),
                    'wrong closed prefix')
            pose = (log['aux'] if key.startswith('aux/') else log)['captures'][Path(key).name]
            yield slot,key,rec,tcp,nodes,axes@np.array(pose['cam_R']),prefix


def entries(root,groups,calls):
    require(list(calls)==[name+'/'+slot for name,group in groups.items() for slot in group['jobs']]
            and len(calls)==32,'unexpected entry count')
    for family,group in groups.items():
        folder = root/'pilot'/family
        index = read(folder/'acquired.json')
        require(sha(folder/'mechanical.zip')==index['mechanical'],'changed pilot records')
        with ZipFile(folder/'mechanical.zip') as z:
            for slot in group['jobs']:
                name = family+'/'+slot
                require(list(calls[name])==['000_work'],'wrong entry shutter')
                rec = calls[name]['000_work']
                fetch = lambda key:pilot.item(z,index,slot,key)
                log = json.loads(fetch('run.json'))
                pose = log['captures']['000_work']
                raw = fetch('scoring/000_work.npz')
                require(pose['closed'] and pose['sha256']==rec['sha256']==index['frames'][slot+'/000_work.npz']
                        and sha256(raw).hexdigest()==log['scoring_sidecars']['000_work']['sha256'],
                        'changed entry')
                baseline = archive.damage.DamageBaseline(json.loads(fetch('uncut.json')))
                with np.load(BytesIO(raw),allow_pickle=False) as side:
                    require(side['frame_sha256'].item()==rec['sha256'] and side['stamp'].item()==pose['stamp']
                            and np.allclose(side['grip'],0.,atol=1e-6,rtol=0.)
                            and archive.damage.exact_endpoint(baseline.score(side['edges']),0),'bad entry state')
                    R,t = np.array(pose['cam_R']),np.array(pose['cam_t'])
                    tcp = R.T@(side['tcp'][:,3]-t)
                    nodes = (side['nodes']-t)@R
                support = fetch('support.npz')
                require(sha256(support).hexdigest()==json.loads(fetch('result.json'))['support_sha256'],
                        'bad material reference')
                with np.load(BytesIO(support),allow_pickle=False) as state:
                    axes = np.stack([state['u'],state['v']])
                yield name,'000_work',rec,tcp,nodes,axes@R,0


def measure(slot,key,rec,tcp,nodes,axes,prefix):
    obs = rec['result']
    require(0.<=rec['ms'] and np.isfinite(rec['ms']), 'missing elapsed time')
    row = dict(slot=slot,key=key,prefix=prefix,ms=rec['ms'],bound=obs['bound'],correct=False)
    if obs['bound']:
        mark = obs['landmark']
        row['correct'] = obs['jaw']=='closed' and mark is not None and mark['prefix']==prefix
        if row['correct']:
            index = prefix+(2 if prefix else 3)
            target = (nodes[index-1,11]+nodes[index,12])*.5-.0001*axes[1]
            require(archive.close(np.subtract(mark['point_m'],obs['tip_m']),mark['displacement_m'])
                    and obs['tip_m']==obs['chart']['tip_m'],'inconsistent displacement')
            row.update(tip_mm=archive.distance(tcp,obs['tip_m']),
                       rough_mm=archive.distance(tcp,obs['rough_m']),
                       target_mm=archive.distance(target,mark['point_m']),
                       vector_mm=archive.distance(target-tcp,mark['displacement_m']))
    return row


def summary(rows,n):
    require(len(rows)==n,'incorrect denominator')
    usable = [row for row in rows if row['correct'] and row['ms']<=200.]
    errors = {}
    for k in ['rough','tip','target','vector']:
        values = [row[k+'_mm'] for row in usable]
        count = sum(x<.05 for x in values)
        errors[k] = dict(within=count,passed=count==n,maximum=max(values,default=None),
                         p95=float(np.percentile(values,95)) if values else None)
    return dict(n=n,correct=len(usable),timing=archive.timing([r['ms'] for r in rows]),errors=errors)


def score(base,views,out,pin):
    groups = verify(base,views,out,pin)
    rows,stats,digests = {},{},set()
    for name in [off,*PILOTS]:
        calls = read(out/(name+'.json'))
        records = off_axis(views,calls) if name==off else entries(base/name,groups[name],calls)
        items = rows[name] = []
        for data in records:
            obs = data[2]['result']
            if obs['bound']:
                require(obs['digest'] not in digests,'duplicate exposure')
                digests.add(obs['digest'])
            items.append(measure(*data))
        stats[name] = summary(items,64 if name==off else 32)
        print(name,{k:(s['within'],s['maximum']) for k,s in stats[name]['errors'].items()},
              stats[name]['timing']['max_ms'],flush=True)
    write(out/'scores.json',rows)
    ok = {k:all(s['errors'][k]['passed'] for s in stats.values()) for k in ('tip','target','vector')}
    result = dict(lock=pin,scores=sha(out/'scores.json'),groups=stats,digests=len(digests),
                  checks=ok,passed=all(ok.values()) and len(digests)==128,posthoc=True,
                  online=False,closure_authority=False,qualification=False,new_families=0)
    write(out/'summary.json',result)
    print('summary',sha(out/'summary.json'),ok,flush=True)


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
