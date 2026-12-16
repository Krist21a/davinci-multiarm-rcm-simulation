"""Re-evaluate only camera measurements on the 31 remaining P1 development trajectories."""
from pathlib import Path
import sys

import numpy as np

import phase4_open_joint_fit as fit
from phase4_open_joint_fit import ROOT,DATA,HOME,sha,read,emit,check,source,image,reference,TEST
from phase4_open_pool_fit import archive
import phase4_open_pool_worker as worker

ID = fit.ID
CAL = HOME/ID/'calibration'
OUT = DATA/ID/'transfer'
PIN = '5e245b4ae21bf2480a9cd3e85c9c6ccc5a3e18ab01d7986f63213d45c5f7693d'
KEYS = ('settled','open','advanced')


def inventory():
    old = fit.inventory()
    report = read(CAL/'summary.json')
    check(sha(CAL/'summary.json')==PIN and sha(worker.PROFILE)==report['profile']==worker.PIN
          and sha(CAL/'start.json')==report['start'] and read(CAL/'start.json')==old
          and report['n']==12 and report['coverage']==[11]+22*[12]
          and worker.calibration().shape==(23,4),'changed calibration')
    interrupted = HOME/source.ID/'calibration/start.json'
    check(sha(interrupted)==fit.FIRST,'different training split')
    files = [Path(__file__),Path(worker.__file__),interrupted]
    for key in ('start','summary','profile'):
        file = CAL/(key+'.json')
        check(sha(file)==sha(fit.OUT/file.name),'profile copy')
        files.append(file)
    sources = old['sources'].copy()
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    frames = {k:v for k,v in old['frames'].items() if k.split('/')[0] in TEST}
    check(len(frames)==93 and len(set(old['frames'].values())-set(frames.values()))==12,'training overlap')
    return dict(id=ID,calibration=PIN,sources=sources,frames=frames,missing=list(source.MISSING),
        design='Single fixed pooled camera profile. Prior stationary fit must independently succeed '
               'and appear more than 10 mm from the measured edge before refinement. Require the '
               'same optical route, jaw, coarse tip and measured rim. Keep original arrival, closed '
               'and rejection rules. Test the 31 available development trajectories in eight later '
               'batches. Preserve one earlier interruption. Each image is read once, reset before '
               'each sequence. All cases and historical errors have been inspected. Seal before '
               'scoring the candidate with the corresponding mechanical pose. No actuator, movement '
               'or end-to-end timing claim. No training shutter in this comparison.',
        criteria='All closed images with no tip. For both opening and arrival require an observed '
                 'unique open reading, same entrance, profile route and rough tip as the archived '
                 'result, coarse error <=0.40 mm and refined <0.05 mm. Require every arrival result '
                 'exactly unchanged. All 93 camera calls <=200 ms. No substitution after failure.',
        qualification=False,new_families=0,authority=False)


def predict():
    plan = inventory()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    calls = {}
    with worker.channel(archive.archive.constants()) as reader:
        for key,pin in plan['frames'].items():
            if key.endswith('/settled'):
                reader.reset()
            arrays = image(key,pin)
            calls[key] = reader.read(arrays)
    check(inventory()==plan,'changed transfer inputs')
    emit(OUT/'predictions.json',calls)
    emit(OUT/'lock.json',{k:sha(OUT/(k+'.json')) for k in ('start','predictions')})
    print('seal',sha(OUT/'lock.json'),flush=True)


def error(row,point):
    if row.get('tip_m') is None:
        return None,None
    delta = np.asarray(row['tip_m'])*1000.-point
    check(delta.shape==(3,) and np.isfinite(delta).all(),'invalid camera position')
    return float(np.linalg.norm(delta)),delta.tolist()


def grade(key,pin,call,before,saved):
    name,slot,role = key.split('/')
    current = call['result']
    digest = archive.optics.fingerprint(image(key,pin))
    check(call['ms']>0. and call['late']==(call['ms']>200.) and current['digest'] in (None,digest),
          'changed exposure or timing')
    ready = current['bound'] and current['digest']==digest and not call['late']
    row = dict(ready=ready,ms=call['ms'],jaw=current.get('jaw'),digest=digest)
    if role=='settled':
        check(before['work']['settled']['result']['digest']==digest,'different closed image')
        return dict(row,withheld=current.get('tip_m') is None and not current.get('observed'))
    old = before[role]['result']
    point = reference(key,pin)
    initial,xyz = error(old,point)
    base = saved['opening' if role=='open' else 'arrival']
    check(old['digest']==digest and abs(initial-base['tip_mm'])<1.e-8 and base['matched']
          and base['observed'] and old['entrance'] and old.get('arrival',False)==(role=='advanced'),
          'mismatched original reading')
    final,delta = error(current,point)
    coarse,_ = error(dict(tip_m=current.get('rough_m')),point)
    same = all(current.get(k)==old.get(k) for k in ('entrance','arrival','edge_m','rough_m','failed_at'))
    profiles = current.get('profiles') or {}
    route = (current.get('observed',False) and profiles['station']['valid']
             and not profiles['original']['valid'] and bool(worker.distant(current))==(role=='open'))
    return dict(row,original_mm=initial,original_xyz_mm=xyz,tip_mm=final,xyz_mm=delta,coarse_mm=coarse,
                same=same,route=route,identical=old==current)


def summary(rows):
    keys = ['/'.join([g,n,k]) for g in TEST for n in source.SLOTS if (g,n)!=source.MISSING for k in KEYS]
    check(list(rows)==keys and len(set(r['digest'] for r in rows.values()))==len(keys)==93,'lost image')
    closed,opened,arrived = ([r for k,r in rows.items() if k.endswith('/'+tag)] for tag in KEYS)
    def good(r):
        return (r['ready'] and r['jaw']=='open' and r['same'] and r['route']
                and r['coarse_mm'] is not None and r['coarse_mm']<=.4
                and r['tip_mm'] is not None and r['tip_mm']<.05)
    safe = sum(r['ready'] and r['jaw']=='closed' and r['withheld'] for r in closed)
    previous = sum(r['original_mm']<.05 for r in opened)
    accurate = sum(map(good,opened))
    unchanged = sum(good(r) and r['identical'] for r in arrived)
    timely = sum(0.<r['ms']<=200. for r in rows.values())
    measured = [r for r in opened if r['tip_mm'] is not None]
    return dict(calls=len(rows),closed=safe,original=previous,station=accurate,arrival=unchanged,
        timely=timely,missing=1,max_ms=max(r['ms'] for r in rows.values()),
        max_original_mm=max(r['original_mm'] for r in opened),
        max_mm=max((r['tip_mm'] for r in measured),default=None),
        mean_original_z_mm=float(np.mean([r['original_xyz_mm'][2] for r in opened])),
        mean_z_mm=float(np.mean([r['xyz_mm'][2] for r in measured])) if measured else None,
        improved=sum(r['tip_mm']<r['original_mm'] for r in measured),
        passed=safe==accurate==unchanged==31 and timely==93,qualification=False,new_families=0,authority=False)


def score(pin):
    plan = inventory()
    check(plan==read(OUT/'start.json') and sha(OUT/'lock.json')==pin
          and read(OUT/'lock.json')=={k:sha(OUT/(k+'.json')) for k in ('start','predictions')},'unsealed')
    calls = read(OUT/'predictions.json')
    check(list(calls)==list(plan['frames']),'changed coverage')
    rows = {}
    for g in TEST:
        predictions = read(DATA/g/'audit/predictions.json')
        saved = read(HOME/g/'audit/scores.json')
        for key,digest in plan['frames'].items():
            name,n,_ = key.split('/')
            if name==g:
                rows[key] = grade(key,digest,calls[key],predictions[n],saved[n])
    report = summary(rows)
    check(inventory()==plan,'changed scores')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --predict or --score PIN')
        score(sys.argv[2])
