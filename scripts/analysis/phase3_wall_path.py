"""Verify a transverse wall that meets visible background one strip upstream."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy import ndimage as nd

import phase3_transverse_wall as wall
from phase3_transverse_wall import ROOT, base, check, five, optics, reader, split, strips

SPEC = ROOT/'config/task/phase3_wall_path_v1.json'
original = wall.transverse


def spanning_path(j, z, valid, bank, cap, face, banks, owner, rim, successor):
    witness = original(j, z, valid, bank, cap, face, banks, owner, rim, successor)
    if witness.any() or j < 1:
        return witness
    dom, previous = owner == j, owner == j-1
    (a, _), _ = split.local(z, banks, owner, j)
    (b, _), _ = split.local(z, banks, owner, j+1)
    support, upstream = (banks[0][k] | banks[1][k] for k in (j, j-1))
    if a is None or b is None or not support.any() or not upstream.any():
        return witness
    plain = valid & (bank < 0) & (cap < 0) & (face < 0)
    void = previous & plain & ~rim & (z > z[upstream].max()+.002)
    labels, _ = nd.label(void)
    core = nd.binary_erosion(void, structure=strips.FOOTPRINT)
    material = (previous | dom | successor) & plain & rim
    seed = nd.binary_erosion(material & successor & (z-b >= .0001) & (z-b <= .0008),
                             structure=strips.FOOTPRINT)
    edges = strips.edge_graph(material, z, .0001)
    through = strips.grow(seed, material, edges)
    for label in np.unique(labels[core]):
        contacts = nd.binary_dilation(through & previous) & (labels == label)
        if contacts.sum() < 4:
            continue
        from_void = strips.grow(nd.binary_dilation(contacts) & previous, through, edges)
        inside = nd.binary_erosion(from_void & dom & (z-a > .0008), structure=strips.FOOTPRINT)
        near = dom & valid & (z >= z[support].min()-.001) & (z <= z[support].max()+.001)
        shores = [near & ((bank == j+13*s) | np.isin(cap, (2*j+s, 2*j+2+s))) for s in (0, 1)]
        witness = reader.spanning(material & dom, inside, *shores)
        if witness.any():
            return witness
    return witness


def screen(roots, out):
    spec = base.load(SPEC)
    inputs = []
    files = [SPEC, Path(__file__), Path(wall.__file__), Path(split.__file__), Path(reader.__file__)]
    for root, (name, pin) in zip(roots, spec['inputs'].items(), strict=True):
        path = ROOT/'validation/task'/name/'summary.json'
        files.append(path)
        ref = base.load(optics.verify(path, pin))
        optics.verify(root/'registration.json', ref['registration_sha256'])
        for case in ref['cases']:
            folder = root/case['name']
            d = base.load(optics.verify(folder/'run.json', case['run_sha256']))
            inputs.append((name, folder, d, case['events'][-1]['exact']))
    out.mkdir(parents=True, exist_ok=False)
    base.write(out/'registration.json', dict(plan=spec, sources={
        p.relative_to(ROOT).as_posix(): base.sha256(p) for p in files}))
    results = []
    with patch.object(wall, 'transverse', spanning_path):
        for i, (study, folder, data, exact) in enumerate(inputs):
            for key in ('006_review', '010_review'):
                expected = key == '010_review' and exact
                with five.align.camera.file_for(folder, key, data['captures'][key]) as f:
                    args = f['rgb'], f['depth'], float(f['far']), 5
                doc = wall.evaluate(*args)
                tests = {}
                if i == 1 and expected:
                    for j in (3, 4):
                        for defect in ('unprinted', 'invalid', 'flat', 'occluded'):
                            tests[str(j)+'_'+defect] = wall.negative(*args, j, defect)
                results.append(dict(study=study, case=folder.name, frame=key, states=doc['states'],
                                    expected=expected, accepted=doc['candidate'], refusals=tests))
                print(study, folder.name, key, doc['candidate'], expected, tests, flush=True)
    passed = (len(results) == 8 and sum(r['expected'] for r in results) == 3
              and sum(len(r['refusals']) for r in results) == 8
              and all(r['expected'] == r['accepted'] and all(r['refusals'].values()) for r in results))
    base.write(out/'summary.json', dict(registration_sha256=base.sha256(out/'registration.json'),
                                        trials=results, passed=passed))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('roots', nargs=2, type=Path)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    screen(args.roots, args.out)
