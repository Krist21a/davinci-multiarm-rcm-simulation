"""Describe the nearest image-space ink chord per row; never issue a verdict."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from replay_m5_retained_print_v7 import read, sha, write
from cell_certificate_v1 import decode
from ruler_readout import inks


def chords(rgb, z, far):
    bank = inks(rgb)
    cap, face = decode(rgb)
    uninked = (bank < 0) & (cap < 0) & (face < 0)
    good = np.isfinite(z) & (z > 0) & (z < far*.999)
    for j in range(13):
        left, right = (np.argwhere((bank == k) & good) for k in (j, 13+j))
        if not len(left) or not len(right):
            yield dict(row=j, status='missing measured bank')
            continue
        dist, idx = cKDTree(right).query(left)
        a = int(np.argmin(dist))
        p, q = left[a], right[idx[a]]
        count = int(np.max(abs(q-p)))+1
        y, x = np.rint(np.linspace(p, q, count)).astype(int)[1:-1].T
        cross = y, x
        z0, z1 = z[tuple(p)], z[tuple(q)]
        near = good[cross] & uninked[cross] & (z[cross] < min(z0,z1)-.002)
        deep = good[cross] & uninked[cross] & (z[cross] > max(z0,z1)+.002)
        colours = rgb[cross]
        slate = (np.ptp(colours,axis=-1) < 40) & (colours[:,2] > colours[:,0])
        yield dict(row=j, left_uv=p[::-1].tolist(), right_uv=q[::-1].tolist(), sample_px=len(y),
                   near_uninked_px=int(near.sum()), near_blue_gray_px=int((near & slate).sum()),
                   deep_uninked_px=int(deep.sum()), own_center_ink_px=int(np.isin(face[cross], (2*j,2*j+1)).sum()),
                   any_center_ink_px=int((face[cross]>=0).sum()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('frame', 'run', 'out'):
        p.add_argument('--'+key, required=True, type=Path)
    a = p.parse_args()
    source, = (e for e in read(a.run)['events'] if e['event']=='guided_prefix_review')
    if sha(a.frame) != source['frame_sha256'] or a.out.exists():
        raise ValueError('unexpected input seal or existing output')
    with np.load(a.frame, allow_pickle=False) as f:
        rows = list(chords(f['rgb'], f['depth'], f['far'].item()))
    write(a.out, dict(scope='Exploratory nearest same-row ink chords. A deep pixel does not certify the '
                           'lip edges, a shared depth-connected component, or absence of foreground.',
                      frame_sha256=source['frame_sha256'], run_sha256=sha(a.run), rows=rows,
                      authorizes_motion=False))


if __name__ == '__main__':
    main()
