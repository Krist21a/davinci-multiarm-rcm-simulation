"""Lock sensor-only P1 predictions. No result.json, trajectories or scoring files."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter_ns
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts/vision'))
import phase4_plain_read as reader
import phase4_plain_work as work

SPEC = ROOT/'config/learn/phase4_plain_read_v1.json'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    with path.open('x', encoding='utf8', newline='\n') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write('\n')


def register():
    paths = [SPEC, Path(__file__), Path(reader.__file__), Path(work.__file__)]
    return dict(plan=json.loads(SPEC.read_text(encoding='utf8')),
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in paths})


def predict(root, out):
    reg = register()
    out.mkdir(parents=True, exist_ok=False)
    write(out/'registration.json', reg)
    rows = {}
    for folder in sorted(root.glob('probe_*')):
        slot = rows[folder.name] = {}
        reference = None
        for path in sorted(folder.glob('[0-9][0-9][0-9]_*.npz')):
            with np.load(path, allow_pickle=False) as arrays:
                if arrays.files != reg['plan']['inputs']:
                    raise ValueError('sensor channel mismatch')
                inputs = tuple(arrays[k] for k in arrays.files)
            role = path.stem.split('_')[-1]
            if role not in ('work', 'review'):
                raise ValueError('unregistered exposure')
            t = perf_counter_ns()
            result = reader.read(*inputs, reference) if role == 'review' else work.work(*inputs)
            ms = (perf_counter_ns()-t)*1e-6
            if role == 'review' and reference is None:
                reference = result
            slot[path.stem] = dict(sha256=sha(path), ms=ms, result=result)
    write(out/'predictions.json', rows)
    write(out/'lock.json', {k:sha(out/k) for k in ('registration.json', 'predictions.json')})
    print('locked', len(rows), 'episodes', sum(map(len, rows.values())), 'exposures')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    predict(args.root, args.out)
