"""Compare an isolated decomposed WORK reader against the preceding paired replay."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import phase4_work_timing as prior
from phase4_work_timing import ROOT, refresh, trial, readers, entry, lip, hold, sag, pair, read, write, require, sha
from phase4_work_timing import SLOTS, KEYS
import phase4_pose_batch as batch
import phase4_work_split as split

ID = 'phase4_work_split_v1'
SPEC = ROOT/'config/learn'/(ID+'.json')
PIN = 'ee808fa5c6cccc5a65e35147fa88b5280d020a6901a00c031b7fb5a878c18f3f'
OUT = trial.DATA/ID
HOME = ROOT/'validation/task'/ID
METHODS = ('parallel','split')


def setup():
    cfg = read(SPEC)
    old = prior.setup()
    baseline = prior.HOME/'summary.json'
    require(sha(SPEC) == PIN and cfg['id'] == ID and cfg['methods'] == list(METHODS)
            and cfg['rounds'] == 4 and cfg['reader_ms'] == 200 and cfg['limit_ms'] == 100
            and sha(baseline) == cfg['base'] and not read(baseline)['passed']
            and cfg['source'] == old['protocol']['source'] and cfg['delay'] == old['protocol']['delay']
            and pair.projection is batch.optics is readers.direction.projection is pair.depth.rotation.reach
            and batch.optics.tool_pose is batch.reference, 'changed comparison')
    paths = [SPEC,baseline,Path(__file__),Path(split.__file__),Path(batch.__file__),
             ROOT/'scripts/task/m5_v3_rigid_fk.py',ROOT/'scripts/task/m5_v3_rigid_fk_v2.py']
    old['sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    return dict(old,protocol=cfg)


def measure_split(stream, camera, *frame):
    # Both substitutions are scoped to this isolated replay, with no other FK work
    # pending. The clock in Stream encloses all image processing and all three solves.
    def observe(inputs, edge, blade, pool):
        require(edge is blade is pool is None, 'mixed streams')
        return camera.read(inputs)

    model = stream.config[0]
    solver = SimpleNamespace(solve=batch.for_frame(model))
    with patch.object(pair,'observe',observe), patch.object(batch.optics,'tool_pose',solver):
        return stream.measure(*frame)


def run_slot(repeat,slot,config,edge,blade,pool,camera):
    folder = refresh.OUT/slot
    station = lip.station(folder)
    log = read(folder/'run.json')
    control = pair.Stream(config,station,edge,blade,pool)
    candidate = pair.Stream(config,station,None,None)
    result = []
    for i,key in enumerate(KEYS):
        arrays = readers.seq.frame(folder,key,log['captures'])
        for x in arrays:
            x.flags.writeable = False
        image = log['captures'][key]['sha256']
        stamp = log['captures'][key]['stamp']
        q = sag.reach.joint(folder,log,key,image)
        frame = (arrays,image,stamp,q,image,stamp)
        for name in (METHODS if (repeat+9*SLOTS.index(slot)+i)%2 == 0 else METHODS[::-1]):
            sample = (control.measure(*frame) if name == 'parallel'
                      else measure_split(candidate,camera,*frame))
            result.append(dict(repeat=repeat,slot=slot,key=key,method=name,**sample))
    return result


def measure(pin):
    require(pin == PIN and not OUT.exists(), 'wrong experiment or existing run')
    registration = setup()
    config = sag.reach.constants()
    OUT.mkdir(exist_ok=False)
    write(OUT/'start.json',registration)
    files = {}
    constants = entry.archive.constants()
    with (sag.direction.sensor.channel(*constants) as edge, hold.sensor.channel(*constants) as blade,
          ThreadPoolExecutor(2) as pool, split.channel(*constants) as camera):
        for i in range(4):
            for s in SLOTS:
                rows = run_slot(i,s,config,edge,blade,pool,camera)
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
