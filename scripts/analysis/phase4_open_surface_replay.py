"""Freeze open measurements from three completed archives before current-frame scoring."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

import phase4_open_surface_fit as fit
from phase4_open_surface_fit import ROOT, HOME, read, sha, require, write, prior, archive, legacy, FRAMES
import phase4_open_surface_channel as camera

NAMES = [prior.off,*prior.PILOTS]
pilot = prior.pilot
direct = prior.fit.opened.earlier.direct


def sources():
    camera.calibration()
    require(read(HOME/'start.json')==fit.registration()
            and sha(HOME/'start.json')==read(HOME/'fit.json')['start'],'changed intercept')
    files = [Path(__file__),Path(camera.__file__),HOME/'fit.json',HOME/'start.json',
             Path(prior.__file__),Path(pilot.__file__),Path(direct.__file__),
             Path(prior.history.__file__),Path(fit.sequence.closed.__file__)]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in files}


def registration(base,views):
    start,groups = fit.sequence.closed.registration(base,views)
    require(start==read(fit.sequence.CLOSED/'start.json'),'different archive')
    return dict(sources=sources(),previous=start,frames=FRAMES,fit=camera.PIN),groups


def predict(base,views,out):
    start,groups = registration(base,views)
    out.mkdir(exist_ok=False)
    write(out/'start.json',start)
    history = read(archive.PROOF/'predictions.json')
    files = {}
    with camera.channel(*archive.constants()) as reader:
        for name in NAMES:
            predictions = {}
            if name==prior.off:
                for slot,refs in history.items():
                    reader.reset()
                    calls = predictions[slot] = {}
                    for key in FRAMES:
                        path = views/slot/(key+'.npz')
                        pin = refs[key]['sha256']
                        require(sha(path)==pin,'unbound view')
                        calls[key] = prior.exposure(reader,legacy.sensor(path),pin)
            else:
                bg = pilot.data.dictionary(base/name/'dictionary')
                for family,row in groups[name].items():
                    folder = base/name/'pilot'/family
                    record = read(folder/'acquired.json')
                    require(sha(folder/'camera.zip')==record['camera'],'camera changed')
                    with ZipFile(folder/'camera.zip') as z:
                        for slot,job in row['jobs'].items():
                            reader.reset()
                            calls = predictions[family+'/'+slot] = {}
                            seq = pilot.data.Sequence(bg,job['seed'])
                            for key in pilot.data.SHOTS:
                                if key[:-4] not in FRAMES:
                                    seq.step(key)
                                    continue
                                path = slot+'/'+key
                                pin = record['frames'][path]
                                image = seq.decode(z.read(path),key,pin)
                                calls[key[:-4]] = prior.exposure(reader,image,pin)
            dest = out/(name+'.json')
            write(dest,predictions)
            files[name] = sha(dest)
            print('sealed',name,flush=True)
    write(out/'lock.json',dict(start=sha(out/'start.json'),files=files))
    print('lock',sha(out/'lock.json'),flush=True)


def verify(base,views,out,pin):
    start,groups = registration(base,views)
    lock = read(out/'lock.json')
    require(pin==sha(out/'lock.json') and lock['start']==sha(out/'start.json')
            and read(out/'start.json')==start and list(lock['files'])==NAMES
            and all(sha(out/(k+'.json'))==v for k,v in lock['files'].items()),'changed prediction')
    return groups


def off_axis(views,calls):
    refs = read(archive.PROOF/'predictions.json')
    charts = read(archive.CHART/'predictions.json')
    require(list(calls)==list(refs)==fit.sequence.SLOTS,'missing off-axis case')
    for item in read(archive.PROOF/'summary.json')['slots']:
        slot = item['name']
        folder = views/slot
        require(sha(folder/'run.json')==item['run_sha256'] and sha(folder/'result.json')==item['result_sha256']
                and sha(folder/'support.npz')==read(folder/'result.json')['support_sha256']
                and list(calls[slot])==FRAMES,'unbound preparation')
        log = read(folder/'run.json')
        with np.load(folder/'support.npz',allow_pickle=False) as data:
            axis = data['v']
        _,_,_,baseline = legacy.labels(folder,log,'000_work',refs[slot]['000_work']['sha256'])
        damage = archive.damage.DamageBaseline(baseline['edges'])
        for i,key in enumerate(FRAMES):
            rec = calls[slot][key]
            jaw,tcp,nodes,side = legacy.labels(folder,log,key,rec['sha256'])
            prefix,station = direct.station(log,refs[slot],charts[slot],i,key)
            require(jaw=='open' and rec['sha256']==refs[slot][key]['sha256'] and station==(3,5,7,9)[i]
                    and archive.damage.exact_endpoint(damage.score(side['edges']),prefix),'wrong view')
            yield slot,key,rec,tcp,nodes,axis@np.array(log['captures'][key]['cam_R']),station,.10


def entries(root,groups,calls):
    _,_,locks = prior.history.setup(root)
    require(list(calls)==[k+'/'+s for k,g in groups.items() for s in g['jobs']]
            and len(calls)==32,'missing pilot case')
    for family,group in groups.items():
        folder = root/'pilot'/family
        doc = read(folder/'acquired.json')
        previous = folder.parent/'pred'/(family+'.json')
        require(sha(previous)==locks[family] and sha(folder/'mechanical.zip')==doc['mechanical'],
                'changed archive')
        history = read(previous)
        with ZipFile(folder/'mechanical.zip') as z:
            for slot,job in group['jobs'].items():
                name = family+'/'+slot
                fetch = lambda k:pilot.item(z,doc,slot,k)
                log = json.loads(fetch('run.json'))
                support = fetch('support.npz')
                require(sha256(support).hexdigest()==json.loads(fetch('result.json'))['support_sha256']
                        and list(calls[name])==FRAMES and log['closures']==4,'missing preparation')
                with np.load(BytesIO(support),allow_pickle=False) as data:
                    axis = data['v']
                damage = archive.damage.DamageBaseline(json.loads(fetch('uncut.json')))
                for i,key in enumerate(FRAMES):
                    rec = calls[name][key]
                    previous_key = legacy.MAIN[2*i+1]
                    before = log['captures'][previous_key]
                    view = history[slot][previous_key]['optical']
                    pose = log['captures'][key]
                    prefix = view['prefix']
                    require(view['bound'] and view['wall']==('UNCUT' if i==0 else 'FULL')
                            and prefix==(0,3,5,7)[i] and before['stamp']<pose['stamp']
                            and history[slot][previous_key]['sha256']==before['sha256'],'wrong optical prior')
                    raw = fetch('scoring/'+key+'.npz')
                    require(sha256(raw).hexdigest()==log['scoring_sidecars'][key]['sha256'] and not pose['closed']
                            and rec['sha256']==pose['sha256']==doc['frames'][slot+'/'+key+'.npz'],
                            'changed exposure')
                    with np.load(BytesIO(raw),allow_pickle=False) as side:
                        require(side['stamp'].item()==pose['stamp'] and side['frame_sha256'].item()==rec['sha256']
                                and np.allclose(side['grip'],.5,atol=1.e-6,rtol=0.)
                                and archive.damage.exact_endpoint(damage.score(side['edges']),prefix),
                                'wrong opening or prefix')
                        R,t = np.array(pose['cam_R']),np.array(pose['cam_t'])
                        nodes = (side['nodes']-t)@R
                        tcp = R.T@(side['tcp'][:,3]-t)
                    yield name,key,rec,tcp,nodes,axis@R,(3,5,7,9)[i],job['offset_mm'] if i==3 else .10


def measure(slot,key,rec,tcp,nodes,axis,station,offset):
    require(offset in (.10,.36,.50) and np.isfinite(rec['ms']) and rec['ms']>=0.,'bad setting')
    result = rec['result']
    truth = 1000.*(.5*(nodes[station-1,11]+nodes[station,12])-tcp)
    physical = float(axis@truth)
    row = dict(slot=slot,key=key,station=station,offset=offset,ms=rec['ms'],observed=result['bound'],
               actual_mm=physical,actual_residual_mm=float(np.linalg.norm(truth-offset*axis)),passed=False)
    if result['bound']:
        obs = result['material']
        reading = result['distance']
        require(result['jaw']=='open' and result['mode']=='open' and result['tip_m']==reading['tip_m']
                and all(result[k] is None for k in ('landmark','chart','front_m')),'bad open reading')
        errors = fit.errors(obs,reading,tcp,nodes,axis,station)
        predicted = obs['distance_mm']
        correct = obs['station']==station
        contrast = offset==.1 or ((predicted-.43)*(offset-.43)>0 and (physical-.43)*(offset-.43)>0)
        row.update(errors_mm=errors,correct=correct,measured_mm=predicted,support=obs['support'],
                   disagreement_mm=obs['disagreement_mm'],scatter_mm=obs['scatter_mm'],contrast=contrast,
                   measured_residual_mm=float(np.linalg.norm(obs['vector_mm']-offset*np.array(obs['axes'][1]))),
                   passed=bool(correct and contrast and max(errors.values())<.05 and rec['ms']<=200.))
    return row


def summary(rows,n):
    require(len(rows)==n,'missing denominator')
    metrics = {}
    for key in ('tip','diagonal','relative','edge','axial'):
        values = [x['errors_mm'][key] for x in rows if x['observed']]
        metrics[key] = dict(within=sum(v<.05 for v in values),maximum=max(values,default=None))
    return dict(n=n,seen=sum(x['observed'] for x in rows),correct=sum(x.get('correct',False) for x in rows),
                accepted=sum(x['passed'] for x in rows),passed=all(x['passed'] for x in rows),errors=metrics,
                timing=archive.timing([x['ms'] for x in rows]))


def contrast(rows):
    result = {}
    for offset in (.36,.50):
        cases = [x for x in rows if x['offset']==offset]
        require(len(cases)==32 and all(x['station']==9 for x in cases),'missing contrasts')
        measured = [x['measured_mm'] for x in cases if x['observed']]
        result[str(offset)] = dict(n=len(cases),correct=sum(x.get('contrast',False) for x in cases),
                                   low_mm=min(measured,default=None),high_mm=max(measured,default=None))
    return result


def score(base,views,out,pin):
    groups = verify(base,views,out,pin)
    rows,stats,seen = {},{},set()
    for name in NAMES:
        predictions = read(out/(name+'.json'))
        records = off_axis(views,predictions) if name==prior.off else entries(base/name,groups[name],predictions)
        items = rows[name] = []
        for record in records:
            result = record[2]['result']
            if result['bound']:
                require(result['digest'] not in seen,'reused shutter')
                seen.add(result['digest'])
            items.append(measure(*record))
        info = stats[name] = summary(items,32 if name==prior.off else 128)
        print(name,info['seen'],info['accepted'],{k:v['maximum'] for k,v in info['errors'].items()},
              info['timing']['max_ms'],flush=True)
    comparison = contrast(sum(rows.values(),[]))
    ok = (all(x['passed'] for x in stats.values()) and len(seen)==288
          and all(x['correct']==32 for x in comparison.values()))
    write(out/'scores.json',rows)
    write(out/'summary.json',dict(lock=pin,scores=sha(out/'scores.json'),groups=stats,contrast=comparison,
                                  passed=ok,digests=len(seen),posthoc=True,online=False,qualification=False,
                                  closure_authority=False,new_families=0))
    print('summary',sha(out/'summary.json'),ok,comparison,flush=True)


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
