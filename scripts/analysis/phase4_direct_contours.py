"""Direct loaded-to-current contour ablation with two contravening channel swaps per exposure."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

import phase4_waypoint_contours as previous
from phase4_waypoint_contours import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,lock,physical,
                                       PINS,history,K,SCALE,span,source)
import phase4_dual_contours as optical

ID = 'phase4_direct_contours_v1'
OUT = DATA/ID
PIN = 'a858ff77732539978deaf553814422f2bb9c56bd8fb64f3d617ed5d0c4658628'
MODES = ('real','stock_only','jaw_only')
METHODS = ('fused','checked')


def plan():
    p = HOME/previous.ID
    s = read(p/'summary.json')
    check(sha(p/'summary.json')==PIN and read(p/'start.json')==previous.plan()
          and s==dict(previous.summarize(read(p/'scores.json')),scores=sha(p/'scores.json'),
                      lock=sha(p/'lock.json')) and read(p/'lock.json')['start']==sha(p/'start.json'),
          'changed contour comparison')
    return dict(id=ID,parent=PIN,source=sha(Path(__file__)),optical=sha(Path(optical.__file__)),
        baseline=sha(Path(previous.__file__)),modes=list(MODES),methods=list(METHODS),
        design='Post hoc full-resolution ablation, same eight slots as the preceding comparison. '
               'Use the loaded frame directly and match separate oriented gradients of visible '
               'stock and metal with equal normalized weight. Verify bidirectional consistency '
               'and measured tissue depth. Compare to requiring both features to prefer the shift '
               'over zero for motion beyond the cycle radius and both individual peaks within the '
               'radius for near-zero motion. In the two channel controls substitute one field '
               'with its own loaded exposure. Stock supplies both axial depth and the inner column. '
               'Count normal and pull decisions on deliberately conflicting pairs separately. '
               'No simulated slip, no authorization, no change in closed-loop policy or limits.')


def measure(ref,cur,initial,observed):
    anchor = np.asarray(initial['facts']['xyz'],float)
    now = np.asarray(observed['facts']['xyz'],float)
    rows = {}
    for mode in MODES:
        pair = (ref if mode=='jaw_only' else cur,ref if mode=='stock_only' else cur)
        inner = (anchor if mode=='jaw_only' else now)[:,2]
        result = optical.observe((ref,ref),pair,anchor,inner,K,SCALE)
        values = {k:span(dict(facts=dict(xyz=result['reference'])),dict(facts=dict(xyz=result[k])))
                  for k in METHODS}
        rows[mode] = dict(result,values=values)
    return rows


def predict():
    spec = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',spec)
    raw = {}
    for name in PINS:
        for slot in SLOTS:
            key = name+'/'+slot
            p,files,d,records = history(key)
            row = raw[key] = {}
            if not records:
                continue

            def frame(tag):
                path = p/(tag+'.npz')
                check(sha(path)==files[slot+'/'+path.name],'changed WORK')
                with np.load(path,allow_pickle=False) as z:
                    check(z.files==['rgb','depth','valid'],'non-optical data')
                    rgb,depth,valid = arrays = tuple(z[k] for k in z.files)
                f = d['observations'][tag] if tag=='arrival' else d[tag]
                check(np.array_equal(depth>0,valid) and np.isfinite(depth).all()
                      and source.sensor.optics.fingerprint(arrays)==f['digest'],'changed photo')
                return rgb,depth

            ref = frame('arrival')
            for tag,event in records.items():
                cur = frame(tag)
                check(event['ids']==[source.sensor.optics.fingerprint(source.select(a,source.axes(10)))
                      for a in (ref,cur)],'changed pair')
                reply = event['reply']
                row[tag] = measure(ref,cur,reply,reply['current'])
    check(plan()==spec,'different inputs')
    emit(OUT/'predictions.json',raw)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(raw):
    previous_rows = read(HOME/previous.ID/'scores.json')
    check(list(raw)==list(previous_rows),'missing slot')
    rows = {}
    for key,packets in raw.items():
        p,files,d,records = history(key)
        check(list(packets)==list(previous_rows[key])==list(records),'omitted exposure')
        row = rows[key] = {}
        if not packets:
            continue
        check(sha(p/'support.npz')==files[p.name+'/support.npz'],'changed positions')
        with np.load(p/'support.npz',allow_pickle=False) as f:
            nodes = f['nodes']
        for tag,packet in packets.items():
            check(tuple(packet)==MODES,'unreported channel swap')
            old = previous_rows[key][tag]
            i = d[tag]['before']['tick']-1
            check(i+1==old['tick'],'different observation')
            entry = row[tag] = dict(expected=old['expected'],material_mm=old['actual_mm'])
            for mode,obs in packet.items():
                tests = entry[mode] = {}
                for method in METHODS:
                    m = obs['values'][method]
                    check(m==span(dict(facts=dict(xyz=obs['reference'])),dict(facts=dict(xyz=obs[method]))),
                          'changed width support')
                    truth = physical.grade(m,nodes[143],nodes[i]) if mode=='real' else None
                    tests[method] = dict(action=m['action'],mm=m['e_out_mm'],rows=m['rows'],truth=truth,
                        correct=bool(truth and truth['agrees'] and m['action']==old['expected']))
                check(set(tests['checked']['rows'])<=set(tests['fused']['rows']),'added unmeasured rows')
    return rows


def summarize(rows):
    check(list(rows)==[n+'/'+s for n in PINS for s in SLOTS],'wrong comparison')
    entries = [v for r in rows.values() for v in r.values()]

    def summary(items,mode,method):
        results = [v[mode][method] for v in items]
        report = dict(actions=dict(Counter(v['action'] for v in results)))
        if mode=='real':
            errors = [abs(v['truth']['error_mm']) for v in results if v['truth']]
            report.update(correct=sum(v['correct'] for v in results),
                          mae_mm=float(np.mean(errors)) if errors else None)
        return report

    groups = {}
    for label in sorted({v['expected'] for v in entries}):
        group = [v for v in entries if v['expected']==label]
        groups[label] = {mode:{k:summary(group,mode,k) for k in METHODS} for mode in MODES}
    return dict(n=len(entries),swaps=2*len(entries),classes=groups,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed optical comparison')
    rows = grade(read(OUT/'predictions.json'))
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,'seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction receipt')
        score(sys.argv[2])
