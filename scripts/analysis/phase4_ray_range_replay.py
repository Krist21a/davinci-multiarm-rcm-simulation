"""Range-only controls on the sealed angular sampling screen. No change to the live camera."""
import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_ray_phase_replay as base
from phase4_ray_phase_replay import ROOT,rig,rays,read,sha,emit,require,host,trial,entry

ID = 'phase4_ray_range_v1'
OUT = rig.DATA/ID
RANGES = (.15,.18,.21)
HOME = ROOT/'validation/task'/base.ID
PIN = 'eba5a23ec381df3814a7a66e2a7a2170b2677a1c8f0dcd151872d284b6e94c51'
HISTORIC = ROOT/'validation/task/phase4_range_v1/summary.json'


@dataclass(frozen=True)
class Limited:
    lens: rays.Map | None
    far: float

    def sample(self,wide,narrow):
        require(self.far in RANGES,'unregistered range')
        rgb,depth = wide if self.lens is None else self.lens.sample(wide,narrow)
        return rgb,np.where(depth>=self.far,np.float32(0.),depth)

    @property
    def basis(self):
        return np.eye(3) if self.lens is None else self.lens.basis


def registration():
    prior = read(HOME/'summary.json')
    lock = read(HOME/'lock.json')
    require(sha(HOME/'summary.json') == PIN and sha(HOME/'lock.json')==prior['lock']
            and sha(HOME/'scores.json')==prior['scores'] and sha(HOME/'start.json')==lock['start']
            and read(HOME/'start.json')==base.registration() and prior['most']['below']==0
            and all(sha(base.OUT/f)==h for f,h in lock['files'].items())
            and all(str(r) in read(HISTORIC)['scores'] for r in RANGES),'changed angular or range screen')
    return dict(id=ID,parent=PIN,settings=base.ANGLES,ranges=list(RANGES),slots=rig.NAMES,
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in
                         (Path(__file__),Path(base.__file__),HISTORIC,HOME/'start.json',HOME/'summary.json')},
                design='All three previously reported short optical ranges, crossed with every prior angular '
                       'setting and direct native control. Identical RGB, zeros preserved, reject every Z at '
                       'or beyond the far plane, no selective removal, no fill or changed in-range depth. '
                       'Same range on the first shot and all follow-ups, reported in camera intrinsics. No '
                       'retries. Study confined to isolated replay, never use this to relax a live refusal. '
                       'Report raw and reconciled continuation counts separately at each stage. Lock '
                       'predictions before comparing with the original mechanical labels.',
                gates=read(HOME/'start.json')['gates'].split('Per setting ')[-1],
                qualification=False,authority=False)


def acquire():
    reg = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',reg)
    files = {}
    models,selection = host.parameters()
    maps = [None if a is None else rays.Map.build(*a) for a in base.ANGLES]
    with base.ADAPTER.run.__globals__['channel']() as pipe:
        for name,inputs in base.frames():
            data = {}
            for far in RANGES:
                # In the offline host only. Original K and every criterion are restored on exit.
                with patch.object(host,'K',(*host.K[:3],far)):
                    data[str(far)] = [base.series(pipe,Limited(lens,far),inputs,models,selection)
                                      for lens in maps]
            path = OUT/(name+'.json')
            emit(path,data)
            files[path.name] = sha(path)
            print('sealed',name,flush=True)
    require(reg==registration(),'changed inputs')
    emit(OUT/'lock.json',dict(start=sha(OUT/'start.json'),files=files))
    print('lock',sha(OUT/'lock.json'),flush=True)


def compare(sequences,actual):
    stats = base.evaluate(sequences,actual)
    stages = []
    for i in range(5):
        shots = [s[i] for s in sequences.values() if i<len(s)]
        action = Counter(x['row']['action'] for x in shots)
        reasons = Counter(x['refusal'] if x['row']['reason'] is None else x['row']['reason']
                          for x in shots if not x['accepted'])
        numbers = [x['row']['s_hat_mm'] for x in shots if x['row'].get('s_hat_mm') is not None]
        stages.append(dict(n=len(shots),actions=dict(action),passed=sum(x['accepted'] for x in shots),
                           refused=dict(reasons),mm=numbers))
    return dict(stats,stages=stages)


def score(pin):
    lock = read(OUT/'lock.json')
    require(sha(OUT/'lock.json')==pin and lock['start']==sha(OUT/'start.json')
            and read(OUT/'start.json')==registration() and list(lock['files'])==[n+'.json' for n in rig.NAMES]
            and all(sha(OUT/k)==v for k,v in lock['files'].items()),'changed evidence')
    data = {name:read(OUT/(name+'.json')) for name in rig.NAMES}
    raw = read(entry.INPUT/'scores.json')
    actual = {n:{(8,8,9):'PARTIAL',(9,9,9):'FULL'}[tuple(raw[n]['reviews'][-1]['state'])] for n in data}
    for name,tests in data.items():
        before = read(trial.OUT/(name+'.json'))
        require(list(tests)==list(map(str,RANGES)),'range order')
        for slots in tests.values():
            require(len(slots)==len(base.ANGLES),'incomplete hypotheses')
            for seq in slots:
                for i,shot in enumerate(seq):
                    expected = before[f'{2*i+1:03d}_review']
                    require(shot['stamp']==expected['stamp'] and shot['narrow']==expected['digest'],
                            'changed sensor history')
    scores = {}
    summary = {}
    for far in map(str,RANGES):
        items = [dict(compare({n:d[far][k] for n,d in data.items()},actual),setting=setting)
                 for k,setting in enumerate(base.ANGLES)]
        scores[far] = items
        summary[far] = dict(controls=items[0]['refs'],settings=len(items)-1,calls=sum(v['calls'] for v in items),
                            worst_ms=max(v['max_ms'] for v in items),late=sum(v['late'] for v in items),
                            most={k:max(v[k] for v in items) for k in ('refs','accurate','reached','clean')},
                            counts=[sum(v['stages'][i]['n'] for v in items) for i in range(5)],
                            eligible=[v['setting'] for v in items if v['passed']])
    emit(OUT/'scores.json',scores)
    emit(OUT/'summary.json',dict(lock=pin,scores=sha(OUT/'scores.json'),ranges=summary,
                                 new_families=0,authority=False,qualification=False))
    print(summary,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lock')
    args = parser.parse_args()
    if args.lock:
        score(args.lock)
    else:
        acquire()
