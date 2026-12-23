"""Compare visible inner gauge motion with native jaw displacement. No control inputs or outputs."""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_centre_bounds_audit as field
from phase4_centre_bounds_audit import profile,trial,HOME,ROOT,DATA,read,sha,check,emit,lock
from phase4_transverse_observer import action,unit

ID = 'phase4_inner_witness_v1'
OUT = DATA/ID
PIN = '5ddca807f6f84747684d458b7091c498adb6fff52bece6b89184e93b9983eb83'
PROFILE = 'c2c0581f1e0174ed2ed091129ad9fcc95a4f74ac50fd0d30c42d28dfd7fd9b18'
UNK = field.eye.UNKNOWN
SIDES = ('left','right')
METHODS = ('instrument','relative','joint')


def plan():
    for n,pin in ((profile.ID,PROFILE),(field.ID,PIN)):
        p,f = HOME/n,DATA/n
        check(sha(p/'summary.json')==pin==sha(f/'summary.json') and
              sha(f/'lock.json')==read(p/'summary.json')['lock']==sha(p/'lock.json')
              and read(p/'lock.json')==lock(f),'changed measurements')
    files = [Path(__file__),Path(profile.__file__),Path(field.eye.__file__),
             ROOT/'scripts/vision/phase4_transverse_observer.py',ROOT/'scripts/analysis/phase4_hold_chords.py']
    return dict(id=ID,source=PIN,profile=PROFILE,columns=[1,9,14,22],rows=[4,5,6,7],
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},authority=False,
        qualification=False,independent_trials=0,
        design='Known paired image development set. After seeing a 4/1/4/0 column count at loading, '
        'test whether the inner two optical stations can be used on both sides. Compare each '
        'instrument displacement against the displacement relative to the opposite inner landmark '
        'at the same instant. Use the original loaded optical references and current baseline lifts, '
        'no imputation from neighbouring rows, no material identity assumption. Require three '
        'matched rows, MAD <= 0.15 mm and consistent patch signs. Also require both estimates to '
        'agree. Include missing recordings and repeats. Count support and errors per side, full '
        'paired availability and V4 terminal observations. Do not infer full width or issue grants.')


def vote(values):
    labels = {action(v) for v in values}
    return labels.pop() if len(labels)==1 else UNK


def evaluate(rows,delta,sign,patches,size):
    check(rows==sorted(set(rows)) and len(rows)==len(delta) and np.isfinite(delta).all() and
          all(type(k) is int and 4<=k<=7 for k in rows),'invalid optical rows')
    d = mad = None
    votes = dict.fromkeys(METHODS,UNK)
    if len(delta)>=3:
        d = float(np.median(delta))
        mad = float(np.median(abs(delta-d)))
    if patches is not None:
        check(len(patches)==size and np.isfinite(patches).all() and np.ptp(patches)<=.05,'bad channels')
        votes['instrument'] = vote(patches)
        if d is not None and mad<=.15:
            votes['relative'] = vote([x+sign*d for x in patches])
            if votes['relative']==votes['instrument']:
                votes['joint'] = votes['relative']
    return dict(rows=rows,shift_mm=delta.tolist(),median=d,
                     mad=mad,votes=votes)


def measure(a,b,axis,left,right):
    """Positive movement at the inner station towards the right is positive along u."""
    out = {}
    u = unit(axis)
    for v in (a,b):
        check(v.shape==(4,4,3) and np.isfinite(v).all() and (v[:,:,2]>=0.).all(),'bad optical points')
    for side,j,sign,patches,size in (('left',2,-1,left,2),('right',1,1,right,4)):
        valid = (a[:,j,2]>0.)&(b[:,j,2]>0.)
        delta = 1000.*((b[valid,j]-a[valid,j])@u)
        out[side] = evaluate((np.flatnonzero(valid)+4).tolist(),delta,sign,patches,size)
    return dict(sides=out,authority=False)


def collect():
    optical = read(profile.OUT/'predictions.json')['rows']
    features = read(field.OUT/'predictions.json')['rows']
    rows = []
    last = None
    for r,x in zip(optical,features,strict=True):
        key = r['group'],r['slot']
        if key!=last:
            folder,files,d = profile.keys(*key)
            last = key
        tags = [v for k,v in d.items() if k.startswith('recovery_') and
                isinstance(v,dict) and v.get('steps')==r['tick'] and 'digest' in v]
        check(len(tags)==1 and d['second_park']['steps']==353,'ambiguous observation')
        hd = tags[0]
        anchor = d['observations']['arrival']
        ids = [anchor['digest'],hd['digest']]
        check(anchor['steps']==144 and anchor['call']['result']['observed'] and ids[0]!=ids[1] and
              x['right']==r['result']['parts'],'changed optical reference')
        event = hd.get('event')
        a = b = np.zeros((4,4,3))
        if event:
            q = event['reply']
            check(q['current']['transverse']['ids']==ids,'different shutter')
            a = np.array(q['facts']['xyz'])
            b = np.array(q['current']['baseline']['facts']['xyz'])
        ans = measure(a,b,anchor['call']['result']['u'],x['left'],x['right'])
        rows.append(dict(images=ids,observed=bool(event),**ans))
    return rows


def predict(pin):
    check(pin==PIN,'wrong source')
    cfg = plan()
    data = collect()
    check(cfg==plan(),'unstable input')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',dict(rows=data))
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def report(samples):
    result = {}
    for i,side in enumerate(SIDES):
        pairs = [(v['sides'][side],y['labels'][i]) for v,y in samples]
        stats = {}
        for m in METHODS:
            judged = [(v['votes'][m],t) for v,t in pairs if v['votes'][m]!=UNK]
            stats[m] = dict(n=len(judged),errors=sum(z!=t for z,t in judged),
                false_normal=sum(z!=t and z=='in_band' for z,t in judged),
                false_pull=sum(z!=t and z=='would_pull' for z,t in judged))
        result[side] = dict(rows3=sum(len(v['rows'])>=3 for v,_ in pairs),methods=stats)
    return dict(n=len(samples),recorded=sum(v['observed'] for v,_ in samples),
                paired=sum(all(s['votes']['relative']!=UNK for s in v['sides'].values()) for v,_ in samples),
                sides=result)


def summarize(rows,source,bounds):
    groups = dict(all=[],distinct=[],v4=[],last=[])
    terminal = {}
    for a,r,t,x in zip(rows,source['rows'],source['truth'],bounds,strict=True):
        check(not a['authority'] and len(set(a['images']))==2,'unbound samples')
        for k,sign,patches,size in (('left',-1,x['left'],2),('right',1,x['right'],4)):
            v = a['sides'][k]
            check((a['observed'] or not v['rows']) and
                  v==evaluate(v['rows'],np.asarray(v['shift_mm']),sign,patches,size),'changed optical vote')
        item = a,t
        groups['all'].append(item)
        if r['unique']:
            groups['distinct'].append(item)
        if r['group']==trial.ID:
            groups['v4'].append(item)
            terminal[r['slot']] = item
    groups['last'] = list(terminal.values())
    return dict(results={k:report(v) for k,v in groups.items()},authority=False,
                qualification=False,independent_trials=0)


def score(pin):
    cfg = plan()
    x = read(OUT/'predictions.json')
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==cfg and x['rows']==collect(),'different predictions')
    for name in (profile.ID,field.ID):
        p = HOME/name
        check(sha(p/'scores.json')==read(p/'summary.json')['scores']==sha(DATA/name/'scores.json'),
              'changed reference')
    s = summarize(x['rows'],read(HOME/profile.ID/'scores.json'),read(HOME/field.ID/'scores.json')['rows'])
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT) and cfg==plan(),'lost seals')
    emit(OUT/'scores.json',x)
    emit(OUT/'summary.json',dict(s,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'expected input seal')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
