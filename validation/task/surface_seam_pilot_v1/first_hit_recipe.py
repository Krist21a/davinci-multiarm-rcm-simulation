"""Identify the first material row along rays to the left 9 mm ink. Scoring only."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[2]/'scripts/analysis'))
from check_sheet_observability import surface
from capture_surface_seam import sha256, write_new


def first_hits(sample):
    folder = OUT/sample['case']
    path = folder/'structure'/(sample['key']+'.npz')
    if sha256(path) != sample['structure_sha256']:
        raise ValueError('reference changed')
    eye = np.array(json.loads((folder/'oracle.json').read_bytes())['view']['applied_t'])
    with np.load(path, allow_pickle=False) as f:
        faces = surface(f['edges'])
        triangles = f['nodes'].reshape(-1, 3)[faces[:, 1:]]
    # Use interior points rather than pixels so a subpixel strip is not confused
    # with physical self-occlusion. Counts describe these samples, not image area.
    offsets = [(i/10, j/10) for i in range(1, 9) for j in range(1, 10-i)]
    A = triangles[:, 0]
    e1, e2 = triangles[:, 1]-A, triangles[:, 2]-A
    delta = eye-A
    q = np.cross(delta, e1)
    along = np.sum(e2*q, axis=1)
    counts = Counter()
    for idx, (j, a, b, _) in enumerate(faces):
        i = a % 24
        if j != 9 or not (7 <= i <= 11) or (i == 11 and b == a+1):
            continue
        for u, v in offsets:
            point = A[idx]+u*e1[idx]+v*e2[idx]
            depth = np.linalg.norm(point-eye)
            ray = (point-eye)/depth
            h = np.cross(ray, e2)
            det = np.sum(e1*h, axis=1)
            inv = np.divide(1., det, out=np.zeros_like(det), where=abs(det) > 1e-16)
            uu, vv, distance = np.sum(delta*h, axis=1)*inv, (q@ray)*inv, along*inv
            hit = (inv != 0) & (uu >= -1e-9) & (vv >= -1e-9) & (uu+vv <= 1+1e-9) & (distance > 0)
            if not hit[idx] or abs(distance[idx]-depth) > 1e-8:
                raise ValueError('ray does not intersect its source patch')
            near = np.argmin(np.where(hit, distance, np.inf))
            counts['visible' if distance[near] >= depth-1e-6 else f'row_{faces[near, 0]}'] += 1
    return dict(case=sample['case'], actual_mm=sample['actual_mm'], count_by_first_hit=dict(counts))


if __name__ == '__main__':
    source = OUT/'visibility.json'
    data = json.loads(source.read_bytes())
    rows = [first_hits(s) for s in data['samples']]
    write_new(OUT/'first_hits.json', dict(scope='Frozen ray-to-triangle diagnostic on the measured working states; sheet only, two-sided triangles, 36 interior rays per surviving left row-9 face. Not physical camera evidence or a new acceptance gate.',
              visibility_sha256=sha256(source), recipe_sha256=sha256(Path(__file__)), samples=rows))
    print(rows)
