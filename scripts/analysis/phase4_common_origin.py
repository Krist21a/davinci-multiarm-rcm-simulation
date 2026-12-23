"""Retrospective matched-origin diagnostic on the four sealed V4 histories. No optical inputs."""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
from phase4_inner_ceiling import trial,ROOT,HOME,DATA,read,sha,check,emit,lock

ID = 'phase4_common_origin_v1'
OUT = DATA/ID
PIN = '2919b7152835222e3ffe215776c51e2130bf94238561910a9427928667092a9e'
ARMS = ('psm1','psm3')


def plan(pin):
    p = HOME/trial.ID
    s = p/'audit'
    check(sha(s/'summary.json')==pin==PIN and read(s/'summary.json')['scores']==sha(s/'scores.json')
          and sha(p/'lock.json')==read(s/'start.json')['physical']==sha(trial.OUT/'lock.json'),
          'unverified V4 trajectories')
    return dict(id=ID,source=pin,inputs={Path(__file__).relative_to(ROOT).as_posix():sha(Path(__file__))},
        authority=False,qualification=False,independent_trials=0,
        design='Post hoc after observing unequal tool and edge motion with mixed references. '
        'Use every V4 exposure. Compare the signed movement of each tip, all four physical outer '
        'stations and the fixed intersection of active contact node sets, using the same starting '
        'tick 353 and the same physical axis. Positive means inward. Recover the contribution '
        'of 144 to 353 separately. Confirm every contact identity by its local coordinates. '
        'Report median signed axial movement and absolute relative error. Compare tracking on '
        'each side after motion from tick 440 onward. This is not the original slip criterion. '
        'Do not replace the all-original-point health calculation or infer a friction parameter.')


def schedule():
    rows = read(HOME/trial.ID/'audit/scores.json')
    check(len(rows)==4 and all(v['verified'] for v in rows.values()),'missing original')
    return {n:[int(k) for k in x['spans']] for n,x in rows.items()}


def predict(pin):
    cfg = plan(pin)
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',dict(ticks=schedule()))
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def compare(n,ticks):
    p = trial.OUT/n
    f = read(HOME/trial.ID/'lock.json')
    for key in ('support.npz','result.json'):
        check(sha(p/key)==f[n+'/'+key],'changed history')
    with np.load(p/'support.npz',allow_pickle=False) as z:
        nodes,tcp,u = z['nodes'],z['tcp'],z['u']
    history = read(p/'result.json')['monitor']
    check(len(nodes)==len(tcp)==len(history)==ticks[-1] and abs(np.linalg.norm(u)-1.)<1.e-6,
          'incomplete motion')
    samples = {}
    for i,arm in enumerate(ARMS):
        tip = tcp[:,i,:,3]
        axis = u if i==0 else -u
        mesh = nodes.reshape(len(nodes),-1,3)
        common = None
        for j in range(352,len(nodes)):
            cs = history[j]['contacts'][arm]
            ids = {v['node'] for v in cs}
            common = ids if common is None else common & ids
            local = (mesh[j]-tip[j])@tcp[j,i,:,:3]
            check(len(ids)==len(cs) and all(np.linalg.norm(local[c['node']]-c['local_xyz'])<1.e-8
                  for c in cs),'different contact identities')
        check(len(common)>=3,'no consistent contact set')
        outer = [k*24+(1 if i==0 else 22) for k in range(4,8)]
        def travel(j,k,idx):
            return (1000.*(mesh[k,idx]-mesh[j,idx])@axis).tolist()
        obs = {}
        for tick in ticks:
            k = tick-1
            obs[str(tick)] = dict(tip=float(1000.*(tip[k]-tip[352])@axis),
                outer=travel(352,k,outer),contacts=travel(352,k,sorted(common)),
                loaded=travel(143,k,outer))
        samples[arm] = dict(ids=sorted(common),outer=outer,prior=travel(143,352,outer),samples=obs)
    return samples


def summarize(ticks,rows):
    check(list(rows)==list(ticks) and len(rows)==4,'missing slot')
    out = {}
    for arm in ARMS:
        origin,contact,outer = [],[],[]
        for n,seq in ticks.items():
            a = rows[n][arm]
            check(list(a['samples'])==[str(t) for t in seq] and a['ids']==sorted(set(a['ids']))
                  and len(a['ids'])>=3 and len(a['outer'])==4,'incomplete support')
            origin.append(float(np.median(np.abs(a['prior']))))
            for t in seq:
                r = a['samples'][str(t)]
                check(len(r['outer'])==4 and len(r['contacts'])==len(a['ids']) and
                      np.allclose(np.add(a['prior'],r['outer']),r['loaded'],atol=1.e-10,rtol=0.),
                      'incorrect time origin')
                if t>=440:
                    for key,values in (('outer',outer),('contacts',contact)):
                        values.append(float(np.median(np.abs(np.asarray(r[key])-r['tip']))))
        def stat(x):
            return dict(median_mm=float(np.median(x)),maximum_mm=max(x))
        out[arm] = dict(n=len(outer),prior=stat(origin),outer=stat(outer),contacts=stat(contact))
    return dict(results=out,authority=False,qualification=False,independent_trials=0)


def score(pin):
    def verify():
        check(pin==sha(OUT/'lock.json') and lock(OUT)==read(OUT/'lock.json')
              and plan(PIN)==read(OUT/'start.json') and read(OUT/'predictions.json')==dict(ticks=schedule())
              and not (OUT/'scores.json').exists(),'invalid protocol')
    verify()
    ticks = schedule()
    rows = {n:compare(n,seq) for n,seq in ticks.items()}
    result = summarize(ticks,rows)
    verify()
    emit(OUT/'scores.json',dict(ticks=ticks,rows=rows))
    emit(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'expected input seal')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
