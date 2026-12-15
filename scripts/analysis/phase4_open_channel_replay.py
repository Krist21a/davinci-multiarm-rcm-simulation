"""Transfer calibrated WORK distance to previously acquired mixed-traction images."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np

import phase4_camera_packet_replay as packets
from phase4_camera_packet_replay import ROOT, read, sha, write, require, local, data, trial
import phase4_open_distance_check_v2 as revision
import phase4_open_channel as optics

ID = 'phase4_open_channel_v1'
SPEC = ROOT/'config/learn'/(ID+'.json')
OLD = ROOT/'validation/task/phase4_open_distance_v2'
FRAMES = data.SHOTS[::2]


def setup(root):
    spec = read(SPEC)
    require(spec['id']==ID and spec['pilot']==sha(trial.HOME/'summary.json')
            and spec['geometry']==sha(OLD/'summary.json') and read(OLD/'summary.json')['passed']
            and read(OLD/'summary.json')['fit']==spec['fit']==sha(OLD/'fit.json')
            and read(OLD/'start.json')==revision.registration(), 'changed fit')
    fit = read(OLD/'fit.json')
    require(all(sha(OLD/(key+'.json'))==fit[key] for key in ('geometry','scoring','start'))
            and fit['geometry']==optics.PIN, 'calibration drift')
    earlier,groups,lock = packets.setup(root)
    files = [SPEC,Path(__file__),Path(optics.__file__),Path(packets.camera.__file__),
             *[OLD/(k+'.json') for k in ('fit','geometry','start','scoring','summary')]]
    pins = {p.relative_to(ROOT).as_posix():sha(p) for p in files}
    return dict(protocol=spec,sources=pins,previous=earlier),groups,lock


def predict(root,out):
    reg,groups,_ = setup(root)
    bg = data.dictionary(root/'dictionary')
    out.mkdir(exist_ok=False)
    write(out/'start.json',reg)
    files = {}
    with optics.channel(*local.constants()) as reader:
        for name,family in groups.items():
            folder = root/'pilot'/name
            meta = read(folder/'acquired.json')
            require(sha(folder/'camera.zip')==meta['camera'], 'camera changed')
            results = {}
            with ZipFile(folder/'camera.zip') as z:
                for slot,job in family['jobs'].items():
                    seq = data.Sequence(bg,job['seed'])
                    reader.reset()
                    calls = results[slot] = {}
                    for path in data.SHOTS:
                        if path not in FRAMES:
                            seq.step(path)
                            continue
                        location = slot+'/'+path
                        pin = meta['frames'][location]
                        rgb,depth,mask = seq.decode(z.read(location),path,pin)
                        packed = np.ascontiguousarray(rgb[::-1])[::-1],depth,mask
                        t = perf_counter_ns()
                        call = reader.read(packets.camera.packet('work',packed))
                        ms = (perf_counter_ns()-t)*1.e-6
                        if ms>200.:
                            reader.fault = True
                            call = dict(result=optics.work.unknown(call['result']['digest']),late=True,ms=call['ms'])
                        calls[path] = dict(pin=pin,ms=ms,call=call)
                        if call['result']['bound']:
                            require(call['result']['digest']==data.digest((rgb,depth,mask)), 'transport mismatch')
                    require(list(calls)==FRAMES, 'missing calls')
            dest = out/(name+'.json')
            write(dest,results)
            files[name] = sha(dest)
            print('sealed',name,flush=True)
    write(out/'lock.json',dict(start=sha(out/'start.json'),files=files))
    print('locked',sha(out/'lock.json'))


def item(z,doc,slot,key):
    path = slot+'/'+key
    raw = z.read(path)
    require(sha256(raw).hexdigest()==doc['other'][path], 'unbound sidecar')
    return raw


def score_slot(z,doc,slot,job,calls,previous,upper):
    fetch = lambda name:item(z,doc,slot,name)
    log = json.loads(fetch('run.json'))
    result = json.loads(fetch('result.json'))
    support = fetch('support.npz')
    require(sha256(support).hexdigest()==result['support_sha256'] and len(result['room_mm'])==4
            and list(calls)==FRAMES and log['closures']==4, 'incomplete fixture')
    with np.load(BytesIO(support),allow_pickle=False) as f:
        axes = np.stack((f['u'],f['v']))
    baseline = local.damage.DamageBaseline(json.loads(fetch('uncut.json')))
    errors = dict(tip=[],vector=[])
    rows = []
    for j,path in enumerate(FRAMES[1:]):
        record = calls[path]
        obs = record['call']['result']
        key = path[:-4]
        review_key = data.SHOTS[2*j+1][:-4]
        pose = log['captures'][key]
        before = log['captures'][review_key]
        view = previous[review_key]['optical']
        prefix = view['prefix']
        require(previous[review_key]['sha256']==before['sha256'] and before['stamp']<pose['stamp']
                and view['bound'] and prefix==(0,3,5,7)[j]
                and view['wall']==('UNCUT' if j==0 else 'FULL'), 'bad preceding REVIEW')
        station = prefix+(2 if prefix else 3)
        raw = fetch('scoring/'+path)
        require(sha256(raw).hexdigest()==log['scoring_sidecars'][key]['sha256']
                and not pose['closed'] and pose['sha256']==record['pin']==doc['frames'][slot+'/'+path],
                'bad WORK association')
        with np.load(BytesIO(raw),allow_pickle=False) as side:
            require(side['frame_sha256'].item()==record['pin'] and side['stamp'].item()==pose['stamp']
                    and np.allclose(side['grip'],.5,atol=1e-6,rtol=0)
                    and local.damage.exact_endpoint(baseline.score(side['edges']),prefix), 'wrong shutter')
            R,t = np.asarray(pose['cam_R']),np.asarray(pose['cam_t'])
            nodes = (side['nodes']-t)@R
            tcp = R.T@(side['tcp'][:,3]-t)
        B = axes@R
        actual = result['room_mm'][j]
        direct = 1000.*np.min((nodes[station,11:13]-tcp)@B[1])-.30
        require(0.<actual<=direct+.0001, 'unbound sweep room')
        row = dict(station=station,observed=obs['bound'],actual_mm=actual,supported=False)
        rows.append(row)
        if obs['bound']:
            require(obs['jaw']=='open' and all(obs[k] is None for k in ('landmark','front_m','chart')),
                    'unexpected target or jaw')
            measured = obs['distance']
            tip = local.distance(obs['tip_m'],tcp)
            vector = float(np.linalg.norm(measured['vector_mm']-1000.*(nodes[-1,11:13].mean(0)-tcp)))
            errors['tip'].append(tip)
            errors['vector'].append(vector)
            cosine = np.sum(B*measured['axes'],axis=1)
            angle = float(np.degrees(np.arccos(np.clip(cosine,-1.,1.))).max())
            lower = measured['along_mm']-upper[station-1]-.30-.10
            row.update(tip_mm=tip,vector_mm=vector,axis_deg=angle,reserved_mm=lower,
                       supported=0.<lower<=actual,depth_check_mm=measured['depth_check_mm'])
    entry = calls[FRAMES[0]]['call']['result']
    metrics = {k:local.legacy.stats(values,4) for k,values in errors.items()}
    valid = (entry['bound'] and entry['jaw']=='closed' and entry['landmark'] is not None
             and entry['landmark']['prefix']==0)
    passed = (valid and all(r['supported'] and r['axis_deg']<=3 for r in rows)
              and all(s['passed'] for s in metrics.values()))
    return dict(band_m=job['band'],offset_mm=job['offset_mm'],entry=valid,
                metrics=metrics,rows=rows,passed=passed)


def score(root,out,pin):
    reg,groups,reference = setup(root)
    lock = read(out/'lock.json')
    require(pin==sha(out/'lock.json') and sha(out/'start.json')==lock['start']
            and read(out/'start.json')==reg and list(lock['files'])==list(groups)
            and all(sha(out/(k+'.json'))==h for k,h in lock['files'].items()), 'bad lock')
    upper = read(OLD/'scoring.json')['upper_mm']
    scores,times,seen = {},[],set()
    for name,family in groups.items():
        folder = root/'pilot'/name
        meta = read(folder/'acquired.json')
        histories = folder.parent/'pred'/(name+'.json')
        require(sha(histories)==reference[name] and sha(folder/'mechanical.zip')==meta['mechanical'],
                'archive drift')
        previous = read(histories)
        calls = read(out/(name+'.json'))
        with ZipFile(folder/'mechanical.zip') as z:
            for slot,job in family['jobs'].items():
                for path,row in calls[slot].items():
                    require(row['pin']==meta['frames'][slot+'/'+path], 'camera changed')
                    times.append(row['ms'])
                    if row['call']['result']['bound']:
                        seen.add(row['call']['result']['digest'])
                scores[name+'/'+slot] = score_slot(z,meta,slot,job,calls[slot],previous[slot],upper)
    rows = [x for s in scores.values() for x in s['rows']]
    require(len(rows)==128 and len(scores)==32 and len(times)==160, 'wrong denominator')
    measured = [r for r in rows if r['observed']]
    write(out/'scores.json',scores)
    by_band = []
    for band in trial.BANDS:
        for offset in (.36,.50):
            group = [s for s in scores.values() if s['band_m']==band and s['offset_mm']==offset]
            require(len(group)==4, 'wrong group')
            by_band.append(dict(band_m=band,offset_mm=offset,episodes=len(group),
                                passed=sum(s['passed'] for s in group),
                                supported=sum(r['supported'] for s in group for r in s['rows'])))
    passed = len(seen)==160 and max(times)<=200. and all(r['passed'] for r in scores.values())
    summary = dict(lock=pin,scores=sha(out/'scores.json'),timing=local.timing(times),digests=len(seen),
                   entries=sum(s['entry'] for s in scores.values()),open=len(measured),by_band=by_band,
                   above_50um=sum(r['vector_mm']>.05 for r in measured),
                   overestimate=sum(r['reserved_mm']>r['actual_mm'] for r in measured),
                   exhausted=sum(r['reserved_mm']<=0. for r in measured),
                   supported=sum(r['supported'] for r in rows),passed=passed,posthoc=True,
                   online=False,qualification=False,closure_authority=False,new_families=0)
    write(out/'summary.json',summary)
    print({k:v for k,v in summary.items() if k!='by_band'},sha(out/'summary.json'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('predict','score'))
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--lock')
    a = p.parse_args()
    if a.action=='predict':
        predict(a.root,a.out)
    else:
        score(a.root,a.out,a.lock)
