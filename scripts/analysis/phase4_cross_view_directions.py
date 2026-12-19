"""Exploratory post-lock comparison of already measured left and right shaft motion."""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
from phase4_bank_transport_audit import HOME,DATA,read,sha,emit,check,SLOTS,lock
import phase4_left_motion as eye

ID = 'phase4_cross_view_directions_v1'
OUT = DATA/ID
SINGLE = 'phase4_support_crossover_v1'
DOUBLE = 'phase4_bank_challenge_v1'
OLDER = 'phase4_bank_transport_v1'
PINS = {SINGLE:'dbff7c8e314566d561efd43855a51c9840ef4a73a8c1bddac20ab3c71684a539',
        DOUBLE:'b4f424e0fb9252e8530c61c2a96fe8000a3258f4b24d081415fbf142ebe63bdf',
        OLDER:'1f72fbc00b2817068e04c9ced2c65055672a6fa455067117266541a4b5cd9b7d'}
WIDE = ('outline','texture')
LEFT = (*WIDE,'jaw','corner')
METHODS = tuple(a+'_'+b for a in LEFT for b in WIDE)
TICKS = (354,366,374,382,383)


def root(batch):
    return HOME/batch if batch==OLDER else HOME/batch/'field'


def plan():
    for batch,pin in PINS.items():
        p = root(batch)
        s = read(p/'summary.json')
        check(sha(p/'summary.json')==pin and s['scores']==sha(p/'scores.json') and
              s['lock']==sha(p/'lock.json') and (batch==OLDER or
              (s['verified']==4 and s['physical']==sha(p.parent/'lock.json'))),'unsealed source')
    return dict(id=ID,sources=PINS,script=sha(Path(__file__)),direction=sha(Path(eye.__file__)),
          methods=list(METHODS),slots=list(SLOTS),ticks=list(TICKS),
          design='Exploratory after inspecting bilateral errors. Reuse sealed optical readings only. '
          'Compare all four left cues and two wide right cues in the same paired images. Use the '
          'pre-motion HD difference at 354 as origin for both HD estimates. No change in the '
          '0.12 mm direction rule, no fitting or fallback. Retain all three common motion views '
          'per slot, plus all 354 to 383 HD-only views for checking chronology. Exclude 383 from '
          'paired scores because there is no concurrent wide image. Check both arms together '
          'against measured TCP displacement and separately against outer material displacements. '
          'No identification of slip, no material width decision, no new motion or qualification.')


def directions(wide,first,now):
    """No mechanical reference, elapsed time, motion schedule, arm commands or cohort label."""
    def delta(ref,x):
        return None if ref is None or x is None else float(x-ref)
    left = {name:wide['left'][name]['mm'] for name in WIDE}
    left.update(jaw=delta(first['jaw'],now['jaw']),corner=delta(first['corner'],now['corner']))
    right = {name:wide['right'][name]['mm'] for name in WIDE}
    return {a+'_'+b:[eye.direction(x),eye.direction(y)] for a,x in left.items() for b,y in right.items()}


def observe(field,frames):
    check(field['complete'] and all(field['reproduced']) and
          [v['tick'] for v in frames]==list(TICKS)==[v['tick'] for v in field['hd']]
          and [s['tick'] for s in field['shots']]==[353,*TICKS[:-1]],'unsynchronised observations')
    pairs = [p for p in field['pairs'] if p['i']==1]
    check([p['j'] for p in pairs]==[2,3,4],'wrong field order')
    def hd(v):
        return dict(jaw=v['jaw'],corner=v['change']['corner_mm'])
    return [dict(tick=v['tick'],predicted=directions(p['result'],hd(frames[0]),hd(v)))
            for v,p in zip(frames[1:-1],pairs,strict=True)]


def inputs(batch):
    return read(root(batch)/'scores.json')


def predict():
    cfg = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    older = inputs(OLDER)[SINGLE]
    output = {}
    for batch in (SINGLE,DOUBLE):
        rows = inputs(batch)
        check(list(rows)==list(older)==list(SLOTS),'missing slot')
        output[batch] = {}
        for n,row in rows.items():
            f = row['field']
            output[batch][n] = observe(f,older[n]['frames'] if batch==SINGLE else f['bank'])
    check(plan()==cfg,'changed inputs')
    emit(OUT/'predictions.json',output)
    emit(OUT/'lock.json',lock(OUT))
    return sha(OUT/'lock.json')


def summarize(rows):
    check(list(rows)==[SINGLE,DOUBLE],'missing group')
    result = {}
    for group,paths in rows.items():
        check(list(paths)==list(SLOTS),'changed cases')
        for records in paths.values():
            check([f['tick'] for f in records]==list(TICKS[1:-1]),'missing pair')
        samples = [r for cases in paths.values() for r in cases]
        for r in samples:
            check(list(r['predicted'])==list(METHODS) and all(len(x)==2 and
                  set(x)<={'inward','outward','quiet',eye.UNKNOWN} for x in r['predicted'].values())
                  and all(len(r[k])==2 and np.isfinite(r[k]).all() for k in ('tcp_mm','outer_mm')),
                  'missing direction')
        def count(m,ref):
            truth = [[eye.direction(x) for x in v[ref]] for v in samples]
            pairs = list(zip(truth,[v['predicted'][m] for v in samples],strict=True))
            return dict(joint=sum(a==b for a,b in pairs),left=sum(a[0]==b[0] for a,b in pairs),
                        right=sum(a[1]==b[1] for a,b in pairs),unresolved=sum(eye.UNKNOWN in b for a,b in pairs),
                        missed=sum(sum(x!='quiet' and x!=y for x,y in zip(a,b)) for a,b in pairs),
                        false_motion=sum(sum(x=='quiet' and y in ('inward','outward')
                                             for x,y in zip(a,b)) for a,b in pairs))
        result[group] = dict(n=len(samples),tcp={m:count(m,'tcp_mm') for m in METHODS},
                             material={m:count(m,'outer_mm') for m in METHODS})
    return dict(groups=result,exploratory=True,new_trials=0,authority=False,qualification=False)


def score(pin):
    check(pin==sha(OUT/'lock.json') and lock(OUT)==read(OUT/'lock.json')
          and plan()==read(OUT/'start.json'),'changed optical table')
    rows = read(OUT/'predictions.json')
    for batch,paths in rows.items():
        original = inputs(batch)
        for n,records in paths.items():
            f = original[n]['field']
            check(original[n]['verified'] and f['confirmed'],'unverified movement')
            for item,v in zip(records,f['material'][1:-1],strict=True):
                check(item['tick']==v['tick'],'wrong reference')
                item.update(tcp_mm=v['tcp_mm'],outer_mm=v['peripheral_mm'])
    s = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(s,scores=sha(OUT/'scores.json'),lock=pin))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(sys.argv[1:]==['--compare'],'expected --compare')
    score(predict())
