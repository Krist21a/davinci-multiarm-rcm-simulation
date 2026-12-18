"""Locate disagreement in the optical hold after a return, without changing the decision."""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import phase4_post_hold as hold
import phase4_second_registration_replay as former
from phase4_current_surface_replay import HOME,DATA,SLOTS,read,sha,emit,check,replay,load_slot

ID = 'phase4_return_support_v1'
OUT = DATA/ID
STUDIES = former.STUDIES[-3:]+['phase4_visual_resume_v5']
PINS = former.PINS[-3:]+('90934119b5a093660df3db25870673dc2d2a92abb65503024e3d5842bd83b22e',)
WINDOWS = {'2':['third_post','third_park'],'3':['fourth_post','fourth_park']}
ARMS = ('psm1','psm3')


def registration():
    for name,pin in zip(STUDIES,PINS,strict=True):
        root = HOME/name
        report = read(root/'resume/summary.json')
        check(sha(root/'resume/summary.json')==pin and report['physical']==sha(root/'lock.json')
              and report['scores']==sha(root/'resume/scores.json'),'different trial')
    return dict(id=ID,studies=STUDIES,pins=list(PINS),slots=SLOTS,windows=WINDOWS,
        source=sha(Path(__file__)),grade=sha(Path(hold.__file__)),reader=sha(Path(former.prior.__file__)),
        design='Audit all third and fourth return exposures after camera recovery in V2 through V5. '
        'Retain incomplete pairs and refusals. Freeze recorded width measurements before comparing '
        'with the same material columns, outer width, jaw health and per-column movement across the '
        'two consecutive stationary frames. Direct or supplemented readings remain as executed. '
        'No retrospective action, relaxed threshold, new sample, or continuation permission.')


def observations(study,slot):
    _,_,d,_ = load_slot(study,slot)
    results = {}
    for idx,keys in WINDOWS.items():
        events = d['cycles'].get(idx,{}).get('hold',{})
        for key in keys:
            if key not in events:
                continue
            item = events[key]
            row = d[key]
            reply = item['reply']
            cur = reply['current']
            check(item['ids'][0]==d['hold']['arrival']['ids'][0] and row['jaws']==[0.,0.]
                  and row['consumed']==item['timing']['functional'],'wrong exposure')
            if key==keys[1]:
                a = d[keys[0]]
                check(a['steps']+1==row['steps'] and a['q']==row['q']
                      and a['shutter']['sensor']==row['shutter']['sensor']
                      and a['shutter']['during']==row['shutter']['during']
                      and a['digest']!=row['digest'],'unmatched parked pair')
            results[key] = dict(accepted=row['consumed'],tick=row['steps'],digest=row['digest'],
                                measure=cur['measurement'],xyz=cur['facts']['xyz'],
                                adjacent='adjacent' in item,extra='supplement' in item)
    return results


def predict():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    rows = {s+'/'+k:observations(s,k) for s in STUDIES for k in SLOTS}
    check(plan==registration(),'changed comparison')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',replay.lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def compare(first,last,before,after):
    """Only compare visible corresponding columns, never fill in a missing point."""
    a,b = [np.asarray(x['xyz'],float) for x in (first,last)]
    check(a.shape==b.shape==(4,4,3) and np.isfinite([a,b]).all(),'invalid landmark arrays')
    rows = {}
    for j,column in enumerate((1,9,14,22)):
        good = np.flatnonzero((a[:,j,2]>0.)&(b[:,j,2]>0.))
        if not len(good):
            continue
        measurement = 1000.*np.linalg.norm(a[good,j]-b[good,j],axis=1)
        reference = 1000.*np.linalg.norm(before[good+4,column]-after[good+4,column],axis=1)
        rows[str(column)] = dict(rows=(good+4).tolist(),measured_mm=measurement.tolist(),
                                 material_mm=reference.tolist())
    return rows


def evaluate(key,views):
    study,slot = key.split('/')
    folder = DATA/study/slot
    lock = read(HOME/study/'lock.json')
    check(all(sha(folder/f)==lock[slot+'/'+f] for f in ('support.npz','result.json')),'changed mesh')
    monitor = read(folder/'result.json')['monitor']
    with np.load(folder/'support.npz',allow_pickle=False) as z:
        nodes = z['nodes']
    checked = read(HOME/study/'resume/scores.json')[slot]
    rows = {}
    def width(frame):
        return 1000.*np.linalg.norm(frame[4:8,1]-frame[4:8,22],axis=1)
    for stage,keys in WINDOWS.items():
        for tag in keys:
            if tag not in views:
                continue
            o = views[tag]
            step = o['tick']-1
            measurement = o['measure']
            physical = hold.grade(measurement,nodes[143],nodes[step])
            signed = checked['hold'][tag]
            check(physical==signed['physical'] and o['accepted']==signed['functional']
                  and signed['action']==measurement['action'],'unreproduced judgement')
            outer = width(nodes[143])-width(nodes[step])
            error = float(np.median(outer))
            scatter = float(np.median(abs(outer-error)))
            m = monitor[step]
            arms = {}
            for arm in ARMS:
                status = m['health'][arm]
                arms[arm] = dict(state=status['state'],retained=len(status['retained']),
                        count=len(m['contacts'][arm]),deepest_mm=status['deepest_mm'],drift_mm=status['drift_mm'])
            row = rows[tag] = dict(tick=o['tick'],digest=o['digest'],accepted=o['accepted'],
                      verified=signed['verified'],action=measurement['action'],estimate=measurement['e_out_mm'],
                      mad=measurement['MAD_out_mm'],adjacent=o['adjacent'],extra=o['extra'],physical=physical,
                      arms=arms,outer_mm=error,outer_mad_mm=scatter,columns=None)
            if tag==keys[1]:
                row['columns'] = compare(views[keys[0]],o,nodes[step-1],nodes[step])
    return rows


def summarize(rows):
    check(list(rows)==[s+'/'+k for s in STUDIES for k in SLOTS],'incomplete study')
    counts = {}
    for stage,keys in WINDOWS.items():
        group = []
        for values in rows.values():
            if keys[1] in values:
                a,b = [values[k] for k in keys]
                check(a['accepted'] and b['tick']==a['tick']+1 and a['digest']!=b['digest']
                      and b['columns'] is not None,'unbound repeat')
                for col,stats in b['columns'].items():
                    check(col in ('1','9','14','22') and stats['rows']==sorted(set(stats['rows']))
                          and set(stats['rows'])<=set(hold.ROWS) and 0<len(stats['rows'])==
                          len(stats['material_mm'])==len(stats['measured_mm']) and all(
                          np.isfinite(x) and x>=0. for x in stats['measured_mm']+stats['material_mm']),
                          'invalid pair')
            for key in keys:
                if key not in values:
                    continue
                row = values[key]
                check(row['action']==('missing' if row['estimate'] is None else hold.action(
                      row['estimate'],row['mad'])) and (row['accepted'] or not row['verified'])
                      and list(row['arms'])==list(ARMS),'invalid observation')
                group.append(row)
        counts[stage] = dict(views=len(group),refused=sum(not v['accepted'] for v in group),
            verified=sum(v['verified'] for v in group),
            unstable=sum(any(a['state']!='stable' for a in v['arms'].values()) for v in group),
            outside=sum(abs(v['outer_mm'])>.12 or v['outer_mad_mm']>.15 for v in group),
            missing=sum(v['physical'] is None for v in group),
            disagree=sum(v['physical'] is not None and not v['physical']['agrees'] for v in group))
    return dict(slots=len(rows),by_cycle=counts,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==replay.lock(OUT)
          and read(OUT/'start.json')==registration(),'unsealed comparison')
    results = {k:evaluate(k,v) if v else {} for k,v in read(OUT/'predictions.json').items()}
    report = summarize(results)
    emit(OUT/'scores.json',results)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected sealed comparison')
        score(sys.argv[2])
