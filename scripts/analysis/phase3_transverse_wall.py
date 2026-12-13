"""Independent evidence for the transverse wall seen across a strip boundary."""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'task'))
import phase3_depth_bridge as previous
from phase3_depth_bridge import ROOT, base, check, five, optics, reader, split

SPEC = ROOT/'config/task/phase3_transverse_wall_v1.json'
PRIOR = ROOT/'validation/task/phase3_depth_bridge_v1/summary.json'
strips = reader.strips


def transverse(j, z, valid, bank, cap, face, banks, owner, rim, successor):
    dom = owner == j
    support = banks[0][j] | banks[1][j]
    blank = np.zeros_like(dom)
    (a, _), _ = split.local(z, banks, owner, j)
    (b, _), _ = split.local(z, banks, owner, j+1)
    if a is None or b is None or not support.any():
        return blank
    plain = valid & (bank < 0) & (cap < 0) & (face < 0)
    wall = plain & rim & (dom | successor)
    void = plain & dom & ~rim & (z > z[support].max()+.002)
    normal = wall & successor & (z-b >= .0001) & (z-b <= .0008)
    seed = ndimage.binary_erosion(normal, structure=strips.FOOTPRINT)
    connected = strips.grow(seed, wall, strips.edge_graph(wall, z, .0001))
    interior = dom & connected & (z-a > .0008)
    core = ndimage.binary_erosion(interior, structure=strips.FOOTPRINT)
    if not core.any() or np.count_nonzero(ndimage.binary_dilation(interior) & void) < 4:
        return blank
    near = dom & valid & (z >= z[support].min()-.001) & (z <= z[support].max()+.001)
    shores = [near & ((bank == j+13*s) | np.isin(cap, (2*j+s, 2*j+2+s))) for s in (0, 1)]
    return reader.spanning((wall & dom) | void, core, *shores)


def evaluate(rgb, depth, far, target):
    check(target in (5, 7, 9) and rgb.shape == (1920, 2560, 3) and rgb.dtype == np.uint8
          and depth.shape == rgb.shape[:2] and depth.dtype.kind == 'f' and np.isfinite(far) and far > 0,
          'unexpected review format')
    rgb, z = split.screen.crop(rgb, depth)
    bank, valid, banks, owner = reader.grid(rgb, z, far)
    cap, face = strips.decode(rgb)
    pairs = [split.row_evidence(j, rgb, z, bank, cap, face, valid, banks, owner) for j in range(target+2)]
    j = target-2
    if pairs[j][0]['reason'] == 'no resolved recess' and pairs[j+1][0]['status'] == 'OPEN':
        witness = transverse(j, z, valid, bank, cap, face, banks, owner, reader.color(rgb, reader.RIM),
                             pairs[j+1][1])
        if witness.any():
            rec = dict(pairs[j][0], status='OPEN', reason='', transverse=True, spanning_px=int(witness.sum()))
            pairs[j] = rec, witness
    rows, masks = zip(*pairs, strict=True)
    labels, _ = ndimage.label(np.logical_or.reduce(masks[:target]))
    common = set.intersection(*(set(np.unique(labels[m]))-{0} for m in masks[:target]))
    states = [r['status'] for r in rows]
    return dict(states=states, rows=list(rows), continuous=bool(common),
                candidate=bool(common and states == ['OPEN']*target+['INTACT']*2))


def negative(rgb, z, far, target, j, defect):
    raw, full = rgb.copy(), z.copy()
    img, depth = split.screen.crop(raw, full)
    _, _, banks, owner = reader.grid(img, depth, far)
    mask = (owner == j) & reader.color(img, reader.RIM)
    check(mask.any(), 'missing test wall')
    if defect == 'unprinted':
        img[mask] = reader.SKIN
    elif defect == 'invalid':
        depth[mask] = np.nan
    elif defect == 'flat':
        (model, _), _ = split.local(depth, banks, owner, j)
        depth[mask] = model[mask]
    elif defect == 'occluded':
        img[mask] = [11, 13, 17]
        depth[mask] -= .003
    else:
        raise ValueError('unknown defect')
    return not evaluate(raw, full, far, target)['candidate']


def screen(root, out):
    spec = base.load(SPEC)
    prior = base.load(optics.verify(PRIOR, spec['prior_sha256']))
    ref = base.load(optics.verify(previous.PRIOR, base.load(previous.SPEC)['input_sha256']))
    check(prior['selected'] is None and base.sha256(root/'registration.json') == ref['registration_sha256'],
          'unregistered inputs')
    out.mkdir(parents=True, exist_ok=False)
    files = SPEC, PRIOR, previous.PRIOR, previous.SPEC, Path(__file__), Path(split.__file__), Path(reader.__file__)
    base.write(out/'registration.json', dict(plan=spec, sources={
        p.relative_to(ROOT).as_posix(): base.sha256(p) for p in files}))
    results = []
    for case in ref['cases']:
        folder = root/case['name']
        data = base.load(optics.verify(folder/'run.json', case['run_sha256']))
        for k in data['receipts']:
            if k == '002_review':
                continue
            with five.align.camera.file_for(folder, k, data['captures'][k]) as f:
                args = (f['rgb'], f['depth'], float(f['far']), 5)
            doc = evaluate(*args)
            expected = k == '010_review'
            tests = {}
            if expected:
                for j in (3, 4):
                    for defect in ('unprinted', 'invalid', 'flat', 'occluded'):
                        tests[str(j)+'_'+defect] = negative(*args, j, defect)
            results.append(dict(case=case['name'], frame=k, states=doc['states'], expected=expected,
                                accepted=doc['candidate'], refusals=tests))
            print(case['name'], k, doc['states'], tests, flush=True)
    passed = [r['expected'] for r in results] == [False, True, False] and all(
        r['expected'] == r['accepted'] and all(r['refusals'].values()) for r in results)
    base.write(out/'summary.json', dict(registration_sha256=base.sha256(out/'registration.json'),
                                        trials=results, passed=passed))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    screen(args.root, args.out)
