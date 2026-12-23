"""Using only optical receipts for prediction, compare parked framing against sealed projections."""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_parked_silhouette as optical
import phase4_view_replay as replay
from run_phase4_field_step_v2 import ROOT,DATA,HOME,SLOTS,read,sha,emit,check
from phase4_first_sliding import lock

ID = 'phase4_parked_silhouette_v1'
OUT = DATA/ID
BASE = 'phase4_field_step_v2'
SOURCE = DATA/BASE
PIN = '2b708bb93406a6698c2656d7d757af4a76f4c79b15e84a299269d0687279c34c'


def plan(pin):
    p = HOME/BASE/'field'
    prev = read(p/'summary.json')
    original = SOURCE/'field'
    check(pin==sha(p/'summary.json')==PIN==sha(original/'summary.json')
          and sha(p/'lock.json')==prev['lock']==sha(original/'lock.json')
          and sha(SOURCE/'lock.json')==prev['physical']==sha(HOME/BASE/'lock.json')
          and sha(original/'predictions.json')==read(p/'lock.json')['predictions'],
          'unbound optical input')
    files = [Path(__file__),*(Path(m.__file__) for m in (optical,optical.eye,optical.eye.measured,replay))]
    return dict(id=ID,source=pin,inputs={f.relative_to(ROOT).as_posix():sha(f) for f in files},
        authority=False,qualification=False,independent_trials=0,
        design='Known wide frames of the first physical view correction. Include every slot and every '
        'exposure. Compare rejection of any foreground, enclosing rectangle and a depth-limited '
        'metal silhouette including the registered clean template and the current bank. Use the '
        'existing 11 mm reach and 2 mm framing allowance. Register by optical tip and depth only. '
        'Freeze before comparing both projected joints and their connecting segment to the padded '
        'metal region. Compare minimum segment margin to each observed foreground rectangle. '
        'Report misses, apparent clearances and missing observations. No WORK approval or restart.')


def outputs():
    files = read(SOURCE/'lock.json')
    raw = read(SOURCE/'field/predictions.json')
    check(list(raw)==list(SLOTS),'missing source slot')
    rows,clouds = {},{}
    for n,seq in raw.items():
        rows[n],clouds[n] = [],[]
        check(not seq or list(seq)==list(replay.KEYS),'incomplete original triplet')
        for key,entry in seq.items():
            frames = replay.load(SOURCE/n,files,key)
            view = entry['measurement']['view']
            check(replay.camera.optics.fingerprint(frames)==entry['digest'] and
                  optical.eye.contour(frames,view)==entry['measurement']['blade'],'wrong optical record')
            if key==replay.KEYS[0]:
                ref = frames,view
            try:
                row,points = optical.observe(ref,(frames,view))
            except ValueError as exc:
                row,points = dict(unknown=str(exc),authority=False),None
            rows[n].append(dict(row,digest=entry['digest']))
            clouds[n].append(points)
    return rows,clouds


def predict(pin):
    cfg = plan(pin)
    rows,_ = outputs()
    check(cfg==plan(pin),'changed optical source')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',dict(rows=rows))
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def assess(row,points,shot):
    if 'unknown' in row:
        return dict(unknown=True)
    q = shot['projection']
    check(q['found'] and q['consistent'] and q['inside'] and shot['tip_px']==row['tip'],
          'wrong independent projection')
    a,b = np.array(q['projected_px'])
    steps = int(np.ceil(np.linalg.norm(a-b)))+1
    line = np.linspace(a,b,steps)
    nearest = np.linalg.norm(line[:,None,:]-points[None,:,:],axis=2).min(1)
    # Sample spacing <=1 px. Half a pixel bounds the distance to the closest sample.
    reach = float(nearest.max())+.5
    clearance = [optical.gap(line,box)-.5 for box in row['objects']]
    return dict(tip_error_px=float(nearest[0]),pivot_error_px=float(nearest[-1]),
        covered=reach<=row['allowance_px'],max_gap_px=reach,clearance_px=clearance,
        separated=all(z>row['allowance_px'] for z in clearance))


def summarize(rows,checks):
    check(list(rows)==list(checks)==list(SLOTS) and
          [len(v) for v in rows.values()]==[3,3,3,0],'changed exposure schedule')
    counts = {}
    for name in ('no_foreground','box_clear','silhouette_clear'):
        clear = misses = foreground = unknown = seen = 0
        for n,seq in rows.items():
            for r,c in zip(seq,checks[n],strict=True):
                check(not r['authority'] and ('unknown' in r)==('unknown' in c),'invalid evidence')
                if 'unknown' in r:
                    unknown += 1
                    continue
                pad = r['allowance_px']
                check(pad>0. and len(c['clearance_px'])==len(r['objects'])==len(r['box_gap_px'])==
                      len(r['silhouette_gap_px']) and c['covered']==(c['max_gap_px']<=pad)
                      and c['separated']==all(x>pad for x in c['clearance_px'])
                      and r['box_clear']==all(x>0 for x in r['box_gap_px'])
                      and r['silhouette_clear']==all(x>pad for x in r['silhouette_gap_px']),
                      'inconsistent optical comparison')
                seen += int(bool(r['objects']))
                if (not r['objects'] if name=='no_foreground' else r[name]):
                    clear += 1
                    foreground += int(bool(r['objects']))
                    misses += int(not c['separated'] or (name=='silhouette_clear' and not c['covered']))
        counts[name] = dict(clear=clear,with_object=foreground,unverified_clear=misses,
                            object_frames=seen,unknown=unknown)
    return dict(methods=counts,slots=len(rows),missing=[n for n,v in rows.items() if not v],
                exposures=sum(map(len,rows.values())),authority=False,qualification=False,independent_trials=0)


def score(pin):
    def verify():
        check(pin==sha(OUT/'lock.json') and lock(OUT)==read(OUT/'lock.json')
              and read(OUT/'start.json')==plan(PIN) and not (OUT/'scores.json').exists(),'changed forecast')
    verify()
    rows,clouds = outputs()
    check(read(OUT/'predictions.json')==dict(rows=rows),'different optical replay')
    p = HOME/BASE/'field'
    check(sha(p/'scores.json')==read(p/'summary.json')['scores'],'unbound projections')
    truth = read(p/'scores.json')
    checks = {n:[assess(r,c,t) for r,c,t in zip(seq,clouds[n],truth[n]['field']['shots'],strict=True)]
              for n,seq in rows.items()}
    s = summarize(rows,checks)
    verify()
    emit(OUT/'scores.json',dict(rows=rows,checks=checks))
    emit(OUT/'summary.json',dict(s,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'supply existing seal')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
