"""Measure lossless storage on all sealed open-refresh pilot frames, in memory."""
import argparse
from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts/data'))
import phase4_camera_archive as codec

PROOF = ROOT/'validation/task/phase4_open_refresh_v1/summary.json'


def digest(path):
    with path.open('rb') as f:
        return file_digest(f, 'sha256').hexdigest()


def verify(root):
    doc = json.loads(PROOF.read_bytes())
    codec.require(doc['passed'] and len(doc['episodes']) == 8)
    records = {}
    for row in doc['episodes']:
        folder = root/row['name']
        codec.require(digest(folder/'run.json') == row['run_sha256'])
        frames = json.loads((folder/'run.json').read_bytes())['captures']
        codec.require(list(frames) == [f'{i:03d}_'+('review' if i%2 else 'work') for i in range(10)])
        for key, meta in frames.items():
            path = folder/(key+'.npz')
            codec.require(digest(path) == meta['sha256'])
            with np.load(path, allow_pickle=False) as z:
                codec.require(tuple(z.files) == codec.NATIVE)
                inputs = {k:z[k] for k in z.files}
            buf = BytesIO()
            codec.SensorArrays().savez_compressed(buf, **inputs)
            size = buf.tell()
            buf.seek(0)
            output = codec.decode(buf)
            for a, b in zip(inputs.values(), output, strict=True):
                codec.require(a.shape == b.shape and a.dtype == b.dtype and b.flags.c_contiguous
                              and a.tobytes() == b.tobytes())
            records[row['name']+'/'+key] = dict(native=meta['sha256'], bytes=path.stat().st_size,
                                               packed=sha256(buf.getbuffer()).hexdigest(), packed_bytes=size)
        print('verified', row['name'], flush=True)
    codec.require(len(records) == 80)
    return dict(source=digest(PROOF), codec=digest(Path(codec.__file__)), verifier=digest(Path(__file__)),
                flag='PILOT_ARCHIVE_CHECK_ONLY', frames=records,
                bytes=sum(x['bytes'] for x in records.values()),
                packed_bytes=sum(x['packed_bytes'] for x in records.values()))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--out', required=True, type=Path)
    args = p.parse_args()
    report = verify(args.root)
    with args.out.open('x', encoding='utf8', newline='\n') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print('exact', len(report['frames']), report['bytes'], report['packed_bytes'])
