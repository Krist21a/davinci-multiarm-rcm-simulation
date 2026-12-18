"""Post-run comparison of two same-image readings with the independent PBD midpoint.

The original trial must already be scored. Nothing from this script reaches the controller.
"""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','vision','learn')]
import run_phase4_visual_resume_v4 as exp
from run_phase4_visual_resume_v4 import check,read,sha,emit,live,SLOTS
from phase4_resume_surface import a

ARCHIVE = exp.HOME/exp.ID
SUMMARY = ARCHIVE/'resume/summary.json'
SCORES = ARCHIVE/'resume/scores.json'
KEYS = a.tags(3)[2:4]


def evaluate(folder,files,station,score,model,limits):
    name = folder.name
    def sealed(key):
        path = folder/key
        check(files[name+'/'+key]==sha(path),'changed trial file')
        return path
    d = read(sealed('run.json'))
    cycle = d['cycles'].get('3',{})
    ready = 'near' in cycle and all(d.get(k,{}).get('consumed') for k in KEYS)
    opened = len(cycle.get('actions',[]))>=3
    result = dict(ready=ready,opened=opened,closures=d['closures'],verified=score['verified'],
                  reason=score['error'],readings=[])
    check(d['closures']==score['closures'] and (not opened or ready and 'proof' in cycle)
          and (d['closures']<4 or opened),'unverified fourth stroke')
    if not ready:
        return result
    try:
        proof = live.prepare(d,3,station,model,limits)
    except ValueError as exc:
        check('proof' not in cycle and not opened and not score['verified']
              and str(exc)==score['error'],'unreproduced fourth-stage refusal')
        proof = None
    else:
        check(proof==cycle['proof'],'changed staged proof')
    try:
        live.BASE(d,3,station,model,limits)
    except ValueError as exc:
        result['original_refusal'] = str(exc)
    result['accepted'] = proof is not None
    with np.load(sealed('support.npz'),allow_pickle=False) as track:
        xyz,u,v = track['nodes'],track['u'],track['v']
    end = model.pose(np.array(cycle['near']['candidates'][-1]['hypothetical_q']))
    for key in KEYS:
        row = d[key]
        frame = cycle['images'][key]
        o = a.path.observe(frame,row,station,model,'near')
        pose = model.pose(o['q'])
        mid = xyz[row['steps']-1,7,11:13].mean(0)
        truth = a.adjustment.orientation(dict(axes=[u,v]),mid,model,pose,end)
        item = dict(tag=key,tick=row['steps'],digest=o['digest'],physical_ok=bool(truth['ok']),
                    physical_mm=float(1000*((mid-pose[:,3])@v)),
                    original_mm=float(1000*((o['front']-o['tip'])@v)))
        if frame['result'].get('surface'):
            m = live.measurement(frame,o,station)
            revised = live.dual.optical.correct(o,m,live.sensor.METAL_MM,pose[:,3])
            item.update(wall_mm=float(1000*((o['front']-revised['tip'])@v)),
                        face_mm=float(1000*((revised['front']-revised['tip'])@v)),
                        surface_samples=m['rays'],metal_samples=m['blade_samples'])
        result['readings'].append(item)
    return result


def summarize(rows):
    check(list(rows)==SLOTS,'missing participant')
    seen = set()
    ready = []
    for name,item in rows.items():
        measurements = item['readings']
        check(not item['verified'] or item['closures']==4,'incomplete cut')
        check(item['closures']<4 or item['opened'],'missing opening')
        check(not item['opened'] or item.get('accepted'),'opened without optical authority')
        if not item['ready']:
            check(not measurements and 'accepted' not in item,'spurious readings')
            continue
        check([x['tag'] for x in measurements]==list(KEYS) and [x['tick'] for x in measurements]==[494,495],
              'wrong exposure window')
        for x in measurements:
            check(len(x['digest'])==64 and x['digest'] not in seen,'repeated observation')
            seen.add(x['digest'])
            if item['accepted']:
                check(x['surface_samples']>=1200 and x['metal_samples']>=220
                      and np.isfinite([x[k] for k in ('physical_mm','original_mm','wall_mm','face_mm')]).all(),
                      'missing current-frame data')
        ready.append(item)
    return dict(ready=len(ready),accepted=sum(x['accepted'] for x in ready),
                original_accepted=sum('original_refusal' not in x for x in ready),
                recovered=sum('original_refusal' in x and x['accepted'] for x in ready),
                stopped=sum(not x['accepted'] and 'original_refusal' not in x for x in ready),
                physical_violations=sum(x['accepted'] and not all(r['physical_ok'] for r in x['readings'])
                                        for x in ready),authority=False,qualification=False)


def audit(pin):
    check(sha(SUMMARY)==pin,'wrong scored study')
    report = read(SUMMARY)
    check(report['physical']==sha(ARCHIVE/'lock.json')==sha(exp.OUT/'lock.json')
          and report['scores']==sha(SCORES)==sha(exp.OUT/'resume/scores.json'),
          'different acquisition or score')
    files = read(ARCHIVE/'lock.json')
    check(sha(ARCHIVE/'registration.json')==files['registration.json'],'invalid camera')
    station = read(ARCHIVE/'registration.json')['station']
    model,limits,_ = exp.first.reach.constants()
    scores = read(SCORES)
    rows = {name:evaluate(exp.OUT/name,files,station,scores[name],model,limits) for name in SLOTS}
    stats = summarize(rows)
    check(sum(x['verified'] for x in rows.values())==report['verified']
          and sum(x['opened'] for x in rows.values())==report['fourth_openings'],'different outcomes')
    return dict(stats,scored=pin,source=sha(Path(__file__)),rows=rows)


if __name__=='__main__':
    data = audit(sys.argv[1])
    path = exp.OUT/'position.json'
    emit(path,data)
    print(sha(path),{k:v for k,v in data.items() if k!='rows'})
