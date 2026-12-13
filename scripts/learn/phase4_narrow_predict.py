"""Blind narrow ECM predictions. Only registered sensor files enter the observer."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter_ns
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/vision'))
import phase4_narrow_channel as ipc
import phase4_narrow_observer as optics
import phase4_plain_work as work

PLAN = ROOT/'validation/task/phase4_narrow_development_v1/schedule.json'
PIN = '7582402ff06da0944120aebf4fc593d9b44581182289d769e752c4f1b5290a66'
NAMES = [f'probe_{b}_{s}' for b in range(4) for s in range(2)]
SHOTS = [f'{i:03d}_'+('review' if i%2 else 'work') for i in range(10)]
SOURCES = [Path(f) for f in (__file__,ipc.__file__,optics.__file__,work.__file__,
                              optics.chord.__file__,optics.wall.__file__)]


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    with path.open('rb') as stream:
        return sha256_stream(stream)


def sha256_stream(stream):
    h = sha256()
    for block in iter(lambda:stream.read(1048576),b''):
        h.update(block)
    return h.hexdigest()


def put(path,value):
    with path.open('x',encoding='utf8',newline='\n') as f:
        json.dump(value,f,allow_nan=False,indent=2)
        f.write('\n')


def read(path):
    return json.loads(path.read_bytes())


def cohorts():
    check(sha(PLAN)==PIN,'changed schedule')
    jobs = read(PLAN)['jobs']
    return {group:sorted({j['family'] for j in jobs if j['split']==group})
            for group in ('train','calibration','evaluation')}


def source_pins():
    return {p.relative_to(ROOT).as_posix():sha(p) for p in SOURCES}


def sensor_manifest(folder):
    # No structural or simulator metadata. Check membership again when
    # releasing independent labels against the sealed camera hashes.
    items = {}
    for n in NAMES:
        for k in SHOTS:
            path = folder/n/(k+'.npz')
            check(path.is_file() and not path.is_symlink(),'missing native camera file')
            items[n+'/'+k] = sha(path)
    return items


def exposure(path,pin):
    with path.open('rb') as stream:
        check(sha256_stream(stream)==pin,'sensor file changed')
        stream.seek(0)
        with np.load(stream,allow_pickle=False) as z:
            check(z.files==['rgb','depth','valid'],'unexpected sensor channel')
            return tuple(np.ascontiguousarray(z[k]) for k in z.files)


def family(cam,folder,manifest):
    output = {}
    for name in NAMES:
        cam.reset()
        sequence = output[name] = {}
        for key in SHOTS:
            pin = manifest[name+'/'+key]
            inputs = exposure(folder/name/(key+'.npz'),pin)
            if key.endswith('review'):
                row = cam.read(inputs)
                obs = row['result']
                # Retain both independent raw decisions and the composed
                # observation. A late or unbound frame is never credited.
                row['optical'] = obs
                row['result'] = (dict(verdict=obs['wall'],prefix=obs['prefix']) if obs['bound']
                                 else dict(verdict='UNKNOWN',prefix=None))
            else:
                t = perf_counter_ns()
                observed = work.work(*inputs)
                row = dict(result=observed,ms=(perf_counter_ns()-t)*1e-6)
            sequence[key] = dict(row,sha256=pin)
    return output


def advance_training(raw,out):
    """One immutable family per call. Training alone may overlap acquisition."""
    ids = cohorts()['train']
    out.mkdir(parents=True,exist_ok=True)
    identity = dict(schedule=PIN,sources=source_pins(),families=ids)
    if not (out/'training.json').exists():
        put(out/'training.json',identity)
    check(read(out/'training.json')==identity,'changed training inputs')
    previous = sha(out/'training.json')
    manifest,files = {},{}
    for i in ids:
        name = f'family_{i:03d}'
        folder = raw/'train'/name
        record = out/(name+'.json')
        seal = out/(name+'.lock.json')
        meta = out/(name+'.start.json')
        if not seal.exists():
            if not (folder/'acquired.json').is_file():
                return 'pending'
            check(not meta.exists() and not record.exists(),'interrupted exposure, no retry')
            pixels = sensor_manifest(folder)
            put(meta,dict(previous=previous,manifest=pixels,family=i))
            with ipc.channel() as cam:
                result = family(cam,folder,pixels)
            put(record,result)
            put(seal,dict(start=sha(meta),prediction=sha(record)))
            print('bound training family',i,flush=True)
        info = read(meta)
        check(info['previous']==previous and info['family']==i
              and read(seal)==dict(start=sha(meta),prediction=sha(record)),'training chain')
        previous = sha(seal)
        manifest[name],files[name] = info['manifest'],sha(record)
    check(len({v for m in manifest.values() for v in m.values()})==80*len(ids),'duplicate exposure')
    put(out/'start.json',dict(schedule=PIN,sources=source_pins(),split='train',model_sha256=None,
                              manifest=manifest,chain=previous))
    put(out/'lock.json',dict(start=sha(out/'start.json'),files=files,complete=True))
    return 'complete'


def lock_group(raw,out,split,model=None):
    ids = cohorts()[split]
    bundle = read(model) if model else {}
    check((split=='calibration' and bundle.get('stage')=='fit')
          or (split=='evaluation' and bundle.get('stage')=='selected' and bundle.get('ready')),
          'wrong model or release stage')
    out.mkdir(parents=True,exist_ok=False)
    folders = {f'family_{i:03d}':raw/split/f'family_{i:03d}' for i in ids}
    manifest = {k:sensor_manifest(p) for k,p in folders.items()}
    check(len({v for m in manifest.values() for v in m.values()})==80*len(ids),'duplicate exposure')
    put(out/'start.json',dict(schedule=PIN,sources=source_pins(),split=split,
                              model_sha256=sha(model) if model else None,manifest=manifest))
    receipt = dict(start=sha(out/'start.json'),files={},complete=False)
    try:
        with ipc.channel(bundle.get('models'),bundle.get('selection')) as cam:
            for name,folder in folders.items():
                values = family(cam,folder,manifest[name])
                put(out/(name+'.json'),values)
                receipt['files'][name] = sha(out/(name+'.json'))
                print('bound',name,flush=True)
        receipt['complete'] = list(receipt['files'])==list(folders)
    except Exception:
        receipt['error'] = traceback.format_exc()
        raise
    finally:
        put(out/'lock.json',receipt)
    return sha(out/'lock.json')


def verified(out,split,model=None):
    lock = read(out/'lock.json')
    start = read(out/'start.json')
    expected = [f'family_{i:03d}' for i in cohorts()[split]]
    check(lock.get('complete') and lock['start']==sha(out/'start.json') and start['split']==split
          and start['schedule']==PIN and start['sources']==source_pins()
          and start['model_sha256']==(sha(model) if model else None)
          and list(lock['files'])==list(start['manifest'])==expected,'unsealed prediction set')
    for n,pin in lock['files'].items():
        p = out/(n+'.json')
        check(sha(p)==pin,'changed prediction')
        frames = read(p)
        check(list(frames)==NAMES and all(list(v)==SHOTS for v in frames.values())
              and start['manifest'][n]=={k+'/'+f:x['sha256'] for k,v in frames.items() for f,x in v.items()},
              'incomplete prediction binding')
    return lock


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw',type=Path)
    p.add_argument('split',choices=('train','calibration','evaluation'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--model',type=Path)
    a=p.parse_args()
    if a.split=='train':
        check(a.model is None,'no prefit weights in training extraction')
        print(advance_training(a.raw,a.out))
    else:
        print(lock_group(a.raw,a.out,a.split,a.model))
