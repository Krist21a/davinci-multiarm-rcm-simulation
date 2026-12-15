"""Measure overlapping pixel checks and orientation while retaining the three independent readers."""
import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import phase4_split_timing as previous
from phase4_split_timing import (ROOT, refresh, trial, readers, entry, lip, sag, pair, read, write,
                                 require, sha, SLOTS, KEYS, batch, split, prior)
import phase4_work_overlap as overlap

ID = 'phase4_work_overlap_v1'
SPEC = ROOT/'config/learn'/(ID+'.json')
PIN = 'e4a94614bb28428a93449caead08ffcc0bee1c0c249505fbbf518863f95e6474'
OUT = trial.DATA/ID
HOME = ROOT/'validation/task'/ID
METHODS = ('split','overlap')


def setup():
    cfg = read(SPEC)
    old = previous.setup()
    baseline = previous.HOME/'summary.json'
    require(sha(SPEC) == PIN and cfg['id'] == ID and cfg['methods'] == list(METHODS)
            and cfg['rounds'] == 4 and cfg['reader_ms'] == 200 and cfg['limit_ms'] == 100
            and sha(baseline) == cfg['base'] and not read(baseline)['passed']
            and cfg['source'] == old['protocol']['source'] and cfg['delay'] == old['protocol']['delay'],
            'different comparison')
    paths = [SPEC,baseline,Path(__file__),Path(overlap.__file__)]
    old['sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    return dict(old,protocol=cfg)


class Edge:
    """One orientation result for this exact call and its associated joint readback only."""
    def __init__(self, config, q, rotation):
        self.config, self.q, self.rotation = config, q, rotation
        self.call = None
        self.original = readers.direction.orient

    def start(self, call):
        require(self.call is None, 'duplicate edge response')
        self.call = call
        self.error = None
        try:
            self.result = self.original(self.config,self.q,call,self.rotation)
        except (ValueError,KeyError,TypeError,np.linalg.LinAlgError) as exc:
            self.error = exc

    def take(self, config, q, call, rotation):
        require(self.call is not None and call is self.call and config is self.config
                and rotation is self.rotation and np.array_equal(q,self.q),'mismatched orientation')
        self.call = None
        if self.error is not None:
            raise self.error
        return self.result


def measure_overlap(stream, camera, *frame):
    # No computation is moved outside Stream's timer. Only a handle to the original
    # function and the same per-frame cache factory are prepared before the call.
    edge = Edge(stream.config,frame[3],stream.station['rotation'])

    def observe(inputs, first, second, pool):
        require(first is second is pool is None,'unexpected reader')
        return overlap.dispatch(camera,inputs,edge.start)

    solver = SimpleNamespace(solve=batch.for_frame(stream.config[0]))
    with (patch.object(pair,'observe',observe), patch.object(batch.optics,'tool_pose',solver),
          patch.object(readers.direction,'orient',edge.take)):
        return stream.measure(*frame)


def run_slot(repeat,slot,config,control,candidate):
    folder = refresh.OUT/slot
    station = lip.station(folder)
    log = read(folder/'run.json')
    streams = {name:pair.Stream(config,station,None,None) for name in METHODS}
    result = []
    for i,key in enumerate(KEYS):
        arrays = readers.seq.frame(folder,key,log['captures'])
        for x in arrays:
            x.flags.writeable = False
        image = log['captures'][key]['sha256']
        stamp = log['captures'][key]['stamp']
        q = sag.reach.joint(folder,log,key,image)
        frame = arrays,image,stamp,q,image,stamp
        for name in (METHODS if (repeat+9*SLOTS.index(slot)+i)%2 == 0 else METHODS[::-1]):
            sample = (previous.measure_split(streams[name],control,*frame) if name == 'split'
                      else measure_overlap(streams[name],candidate,*frame))
            result.append(dict(repeat=repeat,slot=slot,key=key,method=name,**sample))
    return result


def measure(pin):
    require(pin == PIN and not OUT.exists(), 'changed study or prior attempt')
    registration = setup()
    config = sag.reach.constants()
    OUT.mkdir(exist_ok=False)
    write(OUT/'start.json',registration)
    files = {}
    constants = entry.archive.constants()
    with split.channel(*constants) as control, overlap.channel(*constants) as camera:
        for i in range(4):
            for s in SLOTS:
                rows = run_slot(i,s,config,control,camera)
                dest = OUT/f'{i}_{s}.json'
                write(dest,rows)
                files[dest.name] = sha(dest)
    require(setup() == registration,'worker inputs changed')
    write(OUT/'lock.json', dict(start=sha(OUT/'start.json'),files=files))
    print('lock',sha(OUT/'lock.json'),flush=True)


def verify(pin):
    lock = read(OUT/'lock.json')
    require(sha(OUT/'lock.json') == pin and sha(OUT/'start.json') == lock['start']
            and read(OUT/'start.json') == setup()
            and list(lock['files']) == [f'{i}_{s}.json' for i in range(4) for s in SLOTS]
            and all(sha(OUT/name) == h for name,h in lock['files'].items()), 'unsealed latency run')
    return [row for name in lock['files'] for row in read(OUT/name)]


def summarize(rows,reference):
    # Reuse the sealed scorer with the two arm labels mapped by position only.
    require(all(r['method'] in METHODS for r in rows), 'different arm')
    aliases = dict(zip(METHODS,prior.METHODS,strict=True))
    translated = [dict(r,method=aliases[r['method']]) for r in rows]
    result = prior.summarize(translated,reference)
    result['methods'] = {name:result['methods'][key] for name,key in aliases.items()}
    return result


def compare(pin):
    rows = verify(pin)
    reference = prior.references()
    require(reference == read(prior.HOME/'reference.json') and sha(prior.HOME/'reference.json')
            == read(prior.HOME/'summary.json')['reference'], 'wrong timing reference')
    result = summarize(rows,reference)
    require(rows == verify(pin),'measurements changed')
    write(OUT/'summary.json',dict(**result,lock=pin,reference=sha(prior.HOME/'reference.json'),
          new_families=0,online=False,motion_authority=False,qualification=False))
    print('summary',sha(OUT/'summary.json'),result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('measure','compare'))
    parser.add_argument('--pin',required=True)
    args = parser.parse_args()
    dict(measure=measure,compare=compare)[args.action](args.pin)
