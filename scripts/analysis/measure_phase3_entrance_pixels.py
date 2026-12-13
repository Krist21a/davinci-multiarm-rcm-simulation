"""Locate differences between a native bite and its matched exact-three entrance control."""
import argparse
from pathlib import Path

import numpy as np

import verify_phase3_entrance_wall as audit
from verify_phase3_entrance_wall import base, check, optics, run

SUMMARY = run.ROOT/'validation/task/phase3_entrance_comparison_v2/summary.json'
PROTOCOL = [
    'Describe all five comparisons without any new pass condition. Count changed RGB pixels and depth '
    'values at native resolution, in the fixed viewer crop and in the union of strips 1-5 of both frames.',
    'Use each clean RGB-D frame independently to determine strip ownership. Report absolute depth '
    'differences in mm, maximum absolute joint and camera rotation components, and the camera translation '
    'distance in mm. Do not warp or threshold any pixel. These differences do not establish causality.']


def strips(f):
    rgb, depth = f['rgb'], f['depth']
    roi, _ = audit.reference_regions(rgb, depth, float(f['far']), 2)
    _, _, _, owner = audit.reader.grid(rgb[roi], depth[roi], float(f['far']))
    mask = np.zeros(depth.shape, bool)
    mask[roi] = (owner >= 0) & (owner < 5)
    return mask


def measure(x, y):
    rgb = (x['rgb'] != y['rgb']).any(axis=-1)
    depth = np.abs(x['depth'].astype(float)-y['depth'])*1000
    check(np.isfinite(depth).all(), 'non-finite comparison')
    row = dict(max_abs_q=float(abs(x['q']-y['q']).max()),
               max_abs_rotation=float(abs(x['cam_R']-y['cam_R']).max()),
               translation_mm=float(np.linalg.norm(x['cam_t']-y['cam_t'])*1000))
    for key, roi in [('full', np.s_[:, :]), ('crop', np.s_[845:1073, 1085:1355]), ('strips', strips(x) | strips(y))]:
        z = depth[roi]
        row[key] = dict(pixels=z.size, rgb=int(rgb[roi].sum()), depth=int(np.count_nonzero(z)),
                        p99_mm=float(np.percentile(z, 99)), max_mm=float(z.max()))
    return row


def verify(bites, controls, summary, out):
    doc = base.load(summary)
    check(doc['id'] == 'phase3_entrance_comparison_v2' and len(doc['cases']) == 5
          and not doc['controller_authorized'], 'wrong input')
    spec = dict(comparison_sha256=base.sha256(summary), script_sha256=base.sha256(Path(__file__)),
                protocol=PROTOCOL)
    out.mkdir(parents=True, exist_ok=False)
    base.write(out/'protocol.json', spec)
    results = []
    for ref in doc['cases']:
        name = ref['source']
        a = optics.verify(bites/name/'006_review.npz', ref['actual_sha256'])
        b = optics.verify(controls/(name+'_063')/'clear/native_review.npz', ref['control_sha256'])
        with np.load(a, allow_pickle=False) as x, np.load(b, allow_pickle=False) as y:
            row = measure(x, y)
        check(row['full']['rgb'] == ref['changed_rgb_px'] and row['full']['depth'] == ref['changed_depth_px'],
              'mismatched difference count')
        results.append(dict(source=name, **row))
    base.write(out/'pixels.json', dict(**spec, cases=results, controller_authorized=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('bites', type=Path)
    p.add_argument('controls', type=Path)
    p.add_argument('--summary', type=Path, default=SUMMARY)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    verify(args.bites, args.controls, args.summary, args.out)
