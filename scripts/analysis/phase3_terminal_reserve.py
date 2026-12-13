"""Reserve the optically measured ninth station before planning the last advance."""
import argparse
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import phase3_paired_reserve as paired
from phase3_paired_reserve import align, base, camera, check, optics

original = align.plan


def plan(frame, fk, limits, prefix, amount, angle_deg, fraction):
    if prefix != 7:
        return original(frame, fk, limits, prefix, amount, angle_deg, fraction)
    chart, _, R, t, tip, axis, *_ = align.observe(frame, fk, prefix)
    pixel = optics.optics.pixel_reserve(replace(chart, limit=chart.aim), float(frame['focal']))
    reach = float((R@chart.aim+t-tip)@axis)-pixel-.0003-camera.LIMIT*.001-.00006
    bounded = min(amount, reach)
    q, info = original(frame, fk, limits, prefix, bounded, angle_deg, fraction)
    info.update(ninth_cap_mm=1000*reach, prior_mm=1000*amount)
    return q, info


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--protocol', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    check(base.load(args.protocol)['planner_sha256'] == base.sha256(Path(__file__)), 'planner drift')
    with patch.object(align, 'plan', plan):
        paired.screen(args.root, args.protocol, args.out)
