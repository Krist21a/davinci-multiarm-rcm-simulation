"""Evaluator-only ablation of exact inner motion. No reader or controller may consume these outputs."""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_ninth_joint_audit as pair
from phase4_ninth_joint_audit import HOME,ROOT,DATA,prior,profile,trial,read,sha,check,emit,lock
from phase4_transverse_observer import action,unit
from phase4_pull_cadence import spans,WINDOW

ID = 'phase4_inner_ceiling_v1'
OUT = DATA/ID
PIN = 'acd043b85bf687926cc9ae2a47d08c24252d2716382d594d5ec90d9be607f42f'
MODES = ('jaw','inner','surface')
LABELS = ('would_pull','in_band','overstretch_veto')
NAMES = ('left','right','full')


def plan():
    for name,h in ((pair.ID,PIN),(prior.ID,pair.PIN),(profile.ID,prior.prior.PROFILE)):
        p = HOME/name
        check(sha(p/'summary.json')==h==sha(DATA/name/'summary.json')
              and sha(p/'scores.json')==read(p/'summary.json')['scores']==sha(DATA/name/'scores.json')
              and sha(DATA/name/'lock.json')==read(p/'summary.json')['lock']
              and read(DATA/name/'lock.json')==lock(DATA/name),'wrong development data')
    files = [Path(__file__),Path(prior.__file__),Path(profile.__file__),
             ROOT/'scripts/analysis/phase4_pull_cadence.py',ROOT/'scripts/vision/phase4_transverse_observer.py']
    return dict(id=ID,source=PIN,methods=list(MODES),inputs={f.relative_to(ROOT).as_posix():sha(f) for f in files},
        authority=False,qualification=False,independent_trials=0,
        design='Evaluator only after optical experiments. Would perfect localization of both inner '
        'stations alone solve recovery? Keep the frozen left and right optical jaw displacement '
        'averages from second park. Compare their naive left, right and sum with the same readings '
        'corrected by exact transverse movement of columns 14 and 9 relative to loading. Then '
        'substitute both real outer surface motions for jaw motion. Use the optical transverse axis '
        'and compare with independent three-dimensional material chord changes. All four rows, '
        'original 0.12 mm and MAD 0.15 mm. Count any per-gauge disagreement, false joint pulls, '
        'false normal and missed joint states. Include repeated cases and distinct image pairs. '
        'If errors persist with exact inner motion, do not rely on improving those inner points '
        'alone. No exact or derived movement exported to perception, control or calibration.')


def proposals():
    a = read(profile.OUT/'predictions.json')['rows']
    b = read(prior.OUT/'predictions.json')['rows']
    rows = []
    for x,r in zip(a,b,strict=True):
        check(all(x[k]==r[k] for k in ('group','slot','tick')) and not x['result']['authority']
              and x['left'] is not None and x['estimates']['contour'] is not None,'unpaired inputs')
        rows.append(dict(r,left=x['left'],right=x['estimates']['contour']))
    return rows


def predict(pin):
    check(pin==PIN,'wrong source')
    cfg = plan()
    data = proposals()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',dict(rows=data))
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def methods(r,delta):
    d = np.asarray(delta,float)
    check(d.shape==(4,4) and np.isfinite(d).all() and np.isfinite([r['left'],r['right']]).all(),
          'wrong motion')
    c1,c9,c14,c22 = d.T
    a,b = np.full(4,r['left']),np.full(4,r['right'])
    values = ((a,b,a+b),(a-c14,b+c9,a+b),(c1-c14,c9-c22,c1-c22))
    result = {}
    for mode,q in zip(MODES,values,strict=True):
        row = result[mode] = []
        for x in q:
            mm = float(np.median(x))
            mad = float(np.median(abs(x-mm)))
            row.append(dict(mm=mm,mad=mad,action=action(mm) if mad<=.15 else 'dispersion'))
    return result


def grade(rows):
    results = []
    previous = None
    for r in rows:
        key = r['group'],r['slot']
        if key!=previous:
            g,n = key
            f = HOME/g
            manifest = read(f/'lock.json')
            path = DATA/g/n/'support.npz'
            check(sha(f/'registration.json')==manifest['registration.json'] and
                  sha(path)==manifest[n+'/support.npz'],'unverified material')
            R = np.asarray(read(f/'registration.json')['station']['cam_R'])
            check(np.allclose(R.T@R,np.eye(3),atol=1.e-7),'wrong calibration')
            with np.load(path,allow_pickle=False) as z:
                x = z['nodes']
            previous = key
        a,b = x[143],x[r['tick']-1]
        delta = 1000.*((b-a)[WINDOW][:,[1,9,14,22]]@R)@unit(r['axis'])
        labels = spans(a,b)
        results.append(dict(delta=delta.tolist(),chords=[labels[k] for k in NAMES]))
    return results


def stats(seq):
    info = {}
    for name in MODES:
        rows = [(s[name],t) for s,t in seq]
        errors = np.array([[abs(a['mm']-b['mm']) for a,b in zip(x,y,strict=True)] for x,y in rows])
        counts = [sum(x[i]['action']!=y[i]['action'] for x,y in rows) for i in range(3)]
        states = {}
        for label in LABELS:
            correct = wrong = missed = 0
            for x,y in rows:
                v = all(z['action']==label for z in x)
                t = all(z['action']==label for z in y)
                correct += int(v and t)
                wrong += int(v and not t)
                missed += int(t and not v)
            states[label] = dict(hit=correct,false=wrong,miss=missed)
        info[name] = dict(errors=counts,mae_mm=np.mean(errors,axis=0).tolist(),
                          maximum_mm=np.max(errors,axis=0).tolist(),states=states)
    return dict(n=len(seq),methods=info)


def summarize(rows,results,optical):
    all_rows,unique,v4,last = [],[],[],{}
    seen = set()
    for r,y,q,t in zip(rows,results,optical['rows'],optical['truth'],strict=True):
        check(all(q[k]==r[k] for k in ('group','slot','tick')) and q['left']==r['left'] and
              q['result']['mm']==r['right'] and [x['action'] for x in y['chords']]==t['labels'],
              'wrong landmarks or labels')
        item = methods(r,y['delta']),y['chords']
        all_rows.append(item)
        ids = tuple(r['images'])
        if ids not in seen:
            unique.append(item)
            seen.add(ids)
        if r['group']==trial.ID:
            v4.append(item)
            last[r['slot']] = item
    groups = dict(all=all_rows,distinct=unique,v4=v4,last=list(last.values()))
    return dict(results={k:stats(v) for k,v in groups.items()},
                authority=False,qualification=False,independent_trials=0)


def score(pin):
    raw = read(OUT/'predictions.json')
    def verify():
        check(pin==sha(OUT/'lock.json') and lock(OUT)==read(OUT/'lock.json') and
              plan()==read(OUT/'start.json') and raw['rows']==proposals() and
              not (OUT/'scores.json').exists(),'changed inputs')
    verify()
    values = grade(raw['rows'])
    s = summarize(raw['rows'],values,read(HOME/profile.ID/'scores.json'))
    verify()
    emit(OUT/'scores.json',dict(raw,results=values))
    emit(OUT/'summary.json',dict(s,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'expected input seal')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
