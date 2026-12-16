"""Compare a same-frame wall fit with every near observation on six sealed development batches."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np

import phase4_first_once_replay as replay
from phase4_first_once_replay import ROOT,HOME,SLOTS,read,emit,sha,check,audit
import phase4_wall_fit as fit
from phase4_station_observe import validate_camera
import run_phase4_role_stream as live

ID = 'phase4_wall_fit_v1'
DATA = live.DATA
OUT = DATA/ID
SPEC = ROOT/'config/learn'/(ID+'.json')
PIN = 'b529969d0bd4adb42d714daa17b0ef9e2704a73749b8932205626f8a22a82c18'


def design():
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['tags']==list(replay.near.CLOSE),'wrong wall-fit plan')
    frames = []
    files = [SPEC,Path(__file__),live.GRID,
             *(Path(m.__file__) for m in (fit,fit.original,fit.stage,fit.stage.contour,fit.stage.contour.tip,
                                          fit.stage.contour.tip.first,fit.work,fit.window,fit.window.overlap,
                                          fit.original.landmark,fit.original.near,fit.original.near.previous,
                                          replay,audit,live,audit.archive,audit.reach))]
    for (batch,pin),count in zip(cfg['inputs'].items(),cfg['counts'],strict=True):
        folder = HOME/batch
        scores = read(folder/'audit/scores.json')
        result = read(folder/'audit/summary.json')
        lock = read(folder/'lock.json')
        paths = [folder/k for k in ('lock.json','registration.json','audit/summary.json','audit/scores.json')]
        check(sha(paths[0])==pin==sha(DATA/batch/'lock.json')==result['lock'] and not result['closures']
              and sha(paths[1])==lock['registration.json'] and list(scores)==SLOTS
              and sha(paths[-1])==result['scores'],'unverified trajectory')
        files.extend(paths)
        current = []
        for slot in SLOTS:
            keys = list(scores[slot]['observations'])
            check(keys==list(replay.near.ORDER[:len(keys)]),'changed observation order')
            for tag in keys:
                if tag in cfg['tags']:
                    path = f'{slot}/{tag}.npz'
                    current.append([batch,slot,tag,lock[path]])
        check(len(current)==count,'incomplete history')
        frames.extend(current)
    check(len(frames)==70 and len({r[-1] for r in frames})==70,'missing or repeated frame')
    return dict(plan=cfg,frames=frames,sources={p.relative_to(ROOT).as_posix():sha(p) for p in files})


def image(item):
    batch,slot,tag,pin = item
    path = DATA/batch/slot/(tag+'.npz')
    check(sha(path)==pin,'unregistered photo')
    with np.load(path,allow_pickle=False) as z,patch.dict(audit.host.packet.VIEWS,work=audit.window.VIEW):
        check(z.files==['rgb','depth','valid'],'non-optical input')
        return audit.host.packet.packet('work',tuple(z[k] for k in z.files))


def acquire(plan):
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    outputs = []
    with fit.channel(audit.archive.constants()) as reader:
        episode = None
        for item in plan['frames']:
            if episode!=item[:2]:
                reader.reset()
                episode = item[:2]
            arrays = image(item)
            token = audit.optics.fingerprint(arrays)
            call = reader.read(arrays)
            outputs.append(dict(digest=token,call=call))
        duplicate = reader.read(arrays)
        reader.reset()
        missing = reader.read((arrays[0],np.zeros_like(arrays[1]),np.zeros_like(arrays[2])))
    emit(OUT/'predictions.json',dict(outputs=outputs,duplicate=duplicate,missing=missing))
    check(plan==design(),'changed during measurement')
    emit(OUT/'lock.json',dict(start=sha(OUT/'start.json'),predictions=sha(OUT/'predictions.json')))
    print('seal',sha(OUT/'lock.json'),flush=True)


def point(row,R,t,encoder,expected):
    if not row or row.get('state')!='near' or not row.get('observed') or not row.get('tip_m'):
        return None
    check(row['jaw']=='closed' and row['samples']>=24 and row['detail']['tip_m']==row['tip_m']
          and row['front_m']==row['detail']['front_m'],'inconsistent optical geometry')
    tip = R@row['tip_m']+t
    aim = R@(np.array(row['front_m'])-.001*np.array(row['v']))+t
    def gap(a,b):
        distance = float(np.linalg.norm(a-b)*1000.)
        check(np.isfinite(distance),'invalid point')
        return distance
    a,b,c = gap(tip,aim),gap(encoder,aim),gap(tip,encoder)
    return dict(image_mm=a,encoder_mm=b,agreement_mm=c,setback_mm=gap(aim,expected),
                within=max(a,b,c)<=.40,tip_to_fixture_mm=gap(tip,expected),fk_to_fixture_mm=gap(encoder,expected))


def evaluate(plan,prediction):
    model,_,_ = audit.reach.constants()
    results = []
    episode = None
    for item,rec in zip(plan['frames'],prediction['outputs'],strict=True):
        batch,slot,tag,pin = item
        if episode!=item[:2]:
            episode = item[:2]
            path = DATA/batch/slot
            files = read(HOME/batch/'lock.json')
            check(all(sha(path/k)==files[slot+'/'+k] for k in ('support.npz','run.json')),'changed scoring data')
            log = read(path/'run.json')
            with np.load(path/'support.npz',allow_pickle=False) as z:
                nodes,v = z['nodes'],z['v']
            station = read(HOME/batch/'registration.json')['station']
        pose = live.expected(tag) if batch.startswith('phase4_role_') else station
        R,t = validate_camera(pose)
        frame = log['observations'][tag]
        field = frame['call']['result']
        call = rec['call']
        new = call['result']
        check(log['captures'][tag]['sha256']==pin and frame['digest']==rec['digest']==field['digest']
              and frame['steps']==replay.near.STEPS[replay.near.ORDER.index(tag)],'unbound stated image')
        ok = (not call['late'] and 0.<=call['ms']<=200. and new.get('bound') is True
              and new['digest']==frame['digest'])
        match = ok and new['control']=={k:v for k,v in field.items() if k not in ('digest','bound')}
        encoder = model.pose(np.asarray(frame['q']))[:,3]
        expected = nodes[frame['steps']-1,0,11:13].mean(0)-.001*v
        old = point(field,R,t,encoder,expected)
        revised = point(new.get('estimate'),R,t,encoder,expected) if ok else None
        results.append(dict(batch=batch,slot=slot,tag=tag,digest=rec['digest'],ms=call['ms'],matched=match,
                            prior=old,current=revised,quality=new.get('quality'),refusal=frame.get('refusal')))
    return results


def summary(plan,results,negative):
    check([[r['batch'],r['slot'],r['tag']] for r in results]==[v[:3] for v in plan['frames']]
          and len(results)==len({r['digest'] for r in results})==70,'incomplete scoring')
    def stats(key):
        rows = [r[key] for r in results if r[key] is not None]
        errors = [r['setback_mm'] for r in rows]
        return dict(count=len(rows),within=sum(r['within'] for r in rows),
                    median_mm=median(errors) if errors else None,maximum_mm=max(errors,default=None),
                    worst_visual_mm=max((r['image_mm'] for r in rows),default=None))
    prior,current = stats('prior'),stats('current')
    control = sum(bool(r['matched']) and 0.<=r['ms']<=200. for r in results)
    failures = [r for r in results if r['refusal']=='tip mismatch']
    check(len(failures)==2 and all(r['prior'] and not r['prior']['within'] for r in failures),'lost tip refusals')
    success = (control==current['count']==current['within']==prior['count']==70
               and current['maximum_mm']<=.40 and current['maximum_mm']<prior['maximum_mm']
               and current['median_mm']<prior['median_mm'] and all(negative.values())
               and set(negative)=={'duplicate','missing'})
    return dict(matched=control,prior=prior,current=current,max_ms=max(r['ms'] for r in results),
                refusals=len([r for r in results if r['refusal']]),negative=negative,passed=success,
                new_families=0,action=False,online=False,authority=False)


def score(plan,pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'start.json')==plan
          and read(OUT/'lock.json')==dict(start=sha(OUT/'start.json'),predictions=sha(OUT/'predictions.json')),
          'unsealed optical readings')
    p = read(OUT/'predictions.json')
    negative = {k:not p[k]['late'] and not p[k]['result'].get('estimate') and
                (k!='duplicate' or not p[k]['result']['bound']) for k in ('duplicate','missing')}
    results = evaluate(plan,p)
    report = summary(plan,results,negative)
    check(plan==design() and sha(OUT/'lock.json')==pin
          and read(OUT/'lock.json')['predictions']==sha(OUT/'predictions.json'),'inputs changed during scoring')
    emit(OUT/'scores.json',results)
    emit(OUT/'summary.json',dict(report,scores=sha(OUT/'scores.json'),lock=pin))
    print(report,flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--score')
    args = cli.parse_args()
    if args.score:
        score(design(),args.score)
    else:
        acquire(design())
