"""Run the frozen aperture and single-frame analyses on a paired cohort, then verify prefix identity."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import run_phase4_field_pairs_v2 as trial
from run_phase4_field_pairs_v2 import ROOT,HOME,DATA,SLOTS,sha,read,emit,check,previous
import phase4_field_pair_vision as view
import phase4_field_restart as path

ID = 'phase4_field_pair_vision_v2'
FOLLOW = 'phase4_field_restart_v2'
OUT = DATA/ID
NEXT = DATA/FOLLOW
FIELD = trial.OUT/'field'
OLD = HOME/previous.ID


@contextmanager
def cohort():
    """Bind only the data roots and study identity. Both optical algorithms are unchanged."""
    with (patch.multiple(view,trial=trial,SPEC=trial.PIN,ID=ID,OUT=OUT,FIELD=FIELD),
          patch.multiple(path,trial=trial,ID=FOLLOW,OUT=NEXT,BASE=OUT,FIELD=FIELD)):
        yield


def predict(pin):
    with cohort():
        view.predict(pin)
        path.predict(sha(OUT/'lock.json'))


def prefix(folder,n,files):
    p = folder/n
    def require(name):
        f = p/name
        check(sha(f)==files[n+'/'+name],'changed paired history')
        return f
    d = read(require('run.json'))
    with np.load(require('support.npz'),allow_pickle=False) as raw:
        steps = len(raw['nodes'])
        stop = min(steps,195)
        digest = lambda x:sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
        nodes,tcp = [digest(raw[k][:stop]) for k in ('nodes','tcp')]
    measured = {}
    for tag in (*d['observations'],'open','advanced'):
        if tag not in d and tag not in d['observations']:
            continue
        q = (d['observations'] if tag in d['observations'] else d)[tag]
        check(q['steps']<=stop,'future receipt')
        with np.load(require(tag+'.npz'),allow_pickle=False) as raw:
            check(raw.files==['rgb','depth','valid'],'non-optical fields')
            frames = tuple(raw[k] for k in raw.files)
        check(q['digest']==view.camera.optics.fingerprint(frames),'incorrect original digest')
        measured[tag] = q['digest']
    return dict(steps=steps,prefix=stop,nodes=nodes,tcp=tcp,images=measured,seed=d['seed'],
                consumed=bool(d.get('advanced',{}).get('consumed')),closures=d['closures'])


def summarize(rows,prior,current,base,now):
    check(list(rows)==list(prior)==list(current)==list(SLOTS),'lost paired history')
    matched = 0
    gains = []
    losses = []
    for n,group in rows.items():
        a,b = group['before'],group['after']
        for rec,result in ((a,prior[n]),(b,current[n])):
            check(rec['steps']==result['support']['steps'] and rec['closures']==result['closures']
                  and rec['prefix']==min(195,rec['steps']) and rec['seed']==4241232+SLOTS.index(n),
                  'unbound trace')
        equal = (a['prefix']==b['prefix']==195 and len(a['images'])==10
                 and 'advanced' in a['images'] and 'open' in a['images']
                 and all(a[k]==b[k] for k in ('nodes','tcp','images')))
        matched += equal
        if not a['consumed'] and b['consumed']:
            gains.append(n)
        if a['consumed'] and not b['consumed']:
            losses.append(n)
    passed = bool(matched==4 and not losses and now['verified']==4 and now['actual_moves']==3
                  and now['off_axis']==0 and all(v['verified'] and v['closures']==2 and
                  v['damage']['lost']==10 and v['damage']['exact'] and v['support']['safe']
                  for v in current.values()))
    return dict(matched=matched,gained_arrival=gains,lost_arrival=losses,baseline=base['verified'],
                verified=now['verified'],paired_screen=passed,authority=False,qualification=False,
                independent_trials=0,complete_cuts=0,active_recovery=0)


def compare():
    a,b = [read(f/'summary.json') for f in (OLD/'field',FIELD)]
    for folder,s in ((OLD,a),(trial.OUT,b)):
        check(sha(folder/'lock.json')==s['physical'] and sha(folder/'field/scores.json')==s['scores'],
              'unbound field results')
    check(sha(OLD/'field/summary.json')==read(trial.SPEC)['previous']
          and read(trial.OUT/'lock.json')==trial.seal() and sha(trial.SPEC)==trial.PIN,'different paired study')
    source,files = read(OLD/'lock.json'),read(trial.OUT/'lock.json')
    rows = {n:dict(before=prefix(previous.OUT,n,source),after=prefix(trial.OUT,n,files)) for n in SLOTS}
    report = summarize(rows,read(OLD/'field/scores.json'),read(FIELD/'scores.json'),a,b)
    check(read(NEXT/'summary.json')['parent']==sha(OUT/'summary.json')
          and read(OUT/'summary.json')['parent']==sha(FIELD/'summary.json'),'broken optical history')
    dest = NEXT/'comparison.json'
    emit(dest,dict(report,rows=rows,old=sha(OLD/'field/summary.json'),current=sha(FIELD/'summary.json'),
                   view=sha(OUT/'summary.json'),restart=sha(NEXT/'summary.json'),script=sha(Path(__file__))))
    print('paired',report,flush=True)
    print('comparison',sha(dest),flush=True)


def score(pin):
    with cohort():
        check(sha(NEXT/'lock.json')==pin and sha(OUT/'lock.json')==read(NEXT/'start.json')['source'],
              'different optical seals')
        view.score(sha(OUT/'lock.json'))
        path.score(pin)
    compare()


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'supply optical seal')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
