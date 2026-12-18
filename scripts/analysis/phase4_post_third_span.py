"""Decompose the measured span across an existing slit. Replay only, no action authority."""
from pathlib import Path
import sys

import numpy as np

import phase4_return_support as original
from phase4_entry_witness import ROOT,HOME,DATA,SLOTS,TRIAL_NAMES,load_slot,check,sha,read,emit,lock
from phase4_post_hold import grade as compare
from phase4_return_support import ARMS

ID = 'phase4_post_third_span_v1'
OUT = DATA/ID
TRIALS = TRIAL_NAMES+['phase4_visual_resume_v13']
KEYS = original.WINDOWS['2']
PIN = 'ad26a32e47e850425f9772177962c5d92f31da793df6a01d13de47e16e733e1d'


def plan():
    files = [Path(__file__),Path(original.__file__),Path(original.hold.__file__)]
    for name in TRIALS:
        root = HOME/name
        r = read(root/'resume/summary.json')
        check(sha(root/'lock.json')==r['physical'] and sha(root/'resume/scores.json')==r['scores']
              and (name!=TRIALS[-1] or sha(root/'resume/summary.json')==PIN),'changed trajectory')
        files.extend(root/(k+'.json') for k in ('lock','resume/summary','resume/scores'))
    return dict(id=ID,studies=TRIALS,slots=SLOTS,keys=list(KEYS),
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='All V2-V13 third post and parked optical readings, including refused measurements. '
               'Seal the independently verified optical measurements first. Compare to material '
               'points, outer widths, per-arm original-contact drift and retention. Separate optical '
               'error at reference and at return, and decompose each observed row chord at each '
               'time into the portions between the left point and column 11, columns 11 to 12, '
               'and column 12 to the right point. Project along that frame\'s own chord, preserving '
               'the signed sum. Report changes of these projected distances, not material strain. '
               'Keep all refusals and thresholds. No correction, action, restored trajectory or Q credit.')


def predict():
    info = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    results = {}
    for name in TRIALS:
        for slot in SLOTS:
            _,_,d,_ = load_slot(name,slot)
            entries = results[name+'/'+slot] = {}
            logs = d['cycles'].get('2',{}).get('hold',{})
            for key in KEYS:
                if key not in logs:
                    continue
                event = logs[key]
                item = d[key]
                check(item['jaws']==[0.,0.] and (event['ids'][0]==d['hold']['arrival']['ids'][0])
                      and item['consumed']==event['timing']['functional'],'unsupported frame')
                entries[key] = dict(tick=item['steps'],accepted=item['consumed'],ids=event['ids'],
                                    measure=event['reply']['current']['measurement'])
    check(plan()==info,'changed inputs')
    emit(OUT/'predictions.json',results)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def chords(x,rows,left,right):
    check(left<=11<12<=right,'unsupported global span')
    path = x[rows][:,[left,11,12,right]]
    chord = path[:,-1]-path[:,0]
    length = np.linalg.norm(chord,axis=1)
    check(np.isfinite(path).all() and length.min()>0.,'missing chord')
    parts = np.sum(np.diff(path,axis=1)*(chord/length[:,None])[:,None],axis=2)
    check(np.allclose(parts.sum(1),length,atol=1.e-12,rtol=0.),'unclosed decomposition')
    return parts*1000.


def grade(key,records):
    name,slot = key.split('/')
    proof = read(HOME/name/'resume/scores.json')[slot]
    check(list(records)==[k for k in KEYS if k in proof['hold']],'changed denominator')
    if not records:
        return {}
    p,files,d,_ = load_slot(name,slot)
    check(all(sha(p/f)==files[slot+'/'+f] for f in ('support.npz','result.json')),'changed dynamics')
    log = read(p/'result.json')['monitor']
    with np.load(p/'support.npz',allow_pickle=False) as z:
        nodes = z['nodes']
    out = {}
    for tag,r in records.items():
        signed = proof['hold'][tag]
        now = r['tick']-1
        a,b = nodes[143],nodes[now]
        m = r['measure']
        ref = compare(m,a,b)
        check(ref==signed['physical'] and signed['ids']==r['ids'] and r['accepted']==signed['functional']
              and signed['action']==m['action'] and d[tag]['steps']==r['tick'],'different decision')
        arms = {}
        for arm in ARMS:
            h = log[now]['health'][arm]
            arms[arm] = dict(state=h['state'],retained=len(h['retained']),deepest_mm=h['deepest_mm'],
                             drift_mm=h['drift_mm'],contacts=len(log[now]['contacts'][arm]))
        outer = (chords(a,[4,5,6,7],1,22)-chords(b,[4,5,6,7],1,22)).sum(1)
        v = out[tag] = dict(tick=r['tick'],accepted=r['accepted'],action=m['action'],pair=m['pair'],
            rows=m['rows'],estimate_mm=m['e_out_mm'],physical=ref,arms=arms,outer_mm=float(np.median(outer)))
        if ref is None:
            continue
        first,last = [chords(x,m['rows'],*m['pair']) for x in (a,b)]
        delta = first-last
        before,after = np.asarray(m['ref_mm'])-first.sum(1),np.asarray(m['cur_mm'])-last.sum(1)
        check(np.allclose(delta.sum(1)+before-after,np.subtract(m['ref_mm'],m['cur_mm']),atol=1.e-9,rtol=0.)
              and abs(float(np.median(delta.sum(1)))-ref['width_deficit_mm'])<1.e-9,'unbound span')
        v.update(deficit_parts_mm=delta.tolist(),ref_error_mm=before.tolist(),return_error_mm=after.tolist())
    return out


def summarize(rows):
    check(list(rows)==[n+'/'+s for n in TRIALS for s in SLOTS],'missing trajectory')
    data = [v for r in rows.values() for v in r.values()]
    refused = [v for v in data if not v['accepted']]
    for r in rows.values():
        check(list(r)==list(KEYS[:len(r)]) and (len(r)<2 or r[KEYS[0]]['accepted'] and
              r[KEYS[1]]['tick']==r[KEYS[0]]['tick']+1),'invalid sequence')
    for v in data:
        if v['physical']:
            parts = np.array(v['deficit_parts_mm'])
            check(parts.shape==(len(v['rows']),3) and
                  abs(np.median(parts.sum(1))-v['physical']['width_deficit_mm'])<1.e-9 and
                  abs(np.median(parts.sum(1)+v['ref_error_mm']-v['return_error_mm'])-v['estimate_mm'])<1.e-9,
                  'invalid decomposition')
    return dict(slots=len(rows),views=len(data),refused=len(refused),
        missing=sum(v['physical'] is None for v in data),
        unstable=sum(any(a['state']!='stable' for a in v['arms'].values()) for v in data),
        rejected_in_band=sum(v['physical'] is not None and v['physical']['action']=='in_band' for v in refused),
        accepted_outside=sum(v['accepted'] and (v['physical'] is None or v['physical']['action']!='in_band')
                             for v in data),
        outer_outside=sum(abs(v['outer_mm'])>.12 for v in data),authority=False,qualification=False,new_cuts=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed spans')
    rows = {k:grade(k,v) for k,v in read(OUT/'predictions.json').items()}
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(sys.argv[2])
