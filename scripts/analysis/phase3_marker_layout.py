"""Predict visibility of a relocated yellow marker using previous no-cut RGB-D captures."""
import argparse
from pathlib import Path

import numpy as np

from verify_phase3_ecm_screen import base, camera, check, colors, live, optics, run

ROOT = optics.ROOT
SPEC = ROOT/'config/task/phase3_marker_layout_v1.json'
SCREEN = ROOT/'validation/task/phase3_ecm_screen_v1/summary.json'


def candidates(spec):
    return [[float(r*np.sin(a)*.001), y*.001, float(-r*np.cos(a)*.001)]
            for y in spec['axial_mm'] for r in np.sqrt(spec['radii_squared_mm'])
            for a in np.deg2rad(np.arange(0, 360, spec['angle_step_deg']))]


def area(p):
    a, _, c = np.asarray(colors.MARKER_OFFS)
    return float(.5e6*np.linalg.norm(np.cross(c-a, p-a)))


def observation(frame, fk):
    rgb, depth, f, far = frame['rgb'], frame['depth'], float(frame['focal']), float(frame['far'])
    detector = camera.parent.reader_for(fk, f, far)
    image = rgb.astype(float)
    for i in (0, 2):
        check(detector._marker(image, depth, detector.marker_colours[i])[0] is not None,
              'retained marker absent')
    pose = fk.pose(frame['q'])
    rotation = frame['cam_R'].T@pose[:, :3]@fk.tip_R.T
    origin = frame['cam_R'].T@(pose[:, 3]-frame['cam_t'])-rotation@fk.tip_Y
    return dict(f=f, origin=origin, rotation=rotation, depth=depth, far=far,
                old=colors._mask(image, colors.MARKER_PROX_RGB), ink=live.reader.inks(rgb) >= 0)


def evaluate(p, obs):
    r = colors.MARKER_RADIUS
    f, z = obs['f'], obs['depth']
    h, w = z.shape

    def project(x):
        pos = obs['rotation']@x+obs['origin']
        check(pos[2] > r, 'behind camera')
        uv = np.array([w, h])*.5-.5-pos[:2]*f/pos[2]
        radius = f*r*np.linalg.norm(pos)/(pos[2]*(pos[2]-r))
        return pos, uv, radius

    center, uv, radius = project(p)
    if min(*uv, *([w-1, h-1]-uv)) < radius:
        return None
    gap = np.inf
    for other in (colors.MARKER_DISTAL_OFF, colors.MARKER_THIRD_OFF):
        _, v, size = project(other)
        gap = min(gap, float(np.linalg.norm(v-uv)-radius-size))
        if np.linalg.norm(p-other) < 2*r or gap < 1:
            return None
    lo, hi = np.floor(uv-radius).astype(int), np.ceil(uv+radius).astype(int)
    y, x = np.mgrid[lo[1]:hi[1]+1, lo[0]:hi[0]+1]
    dx, dy = (w*.5-.5-x)/f, (h*.5-.5-y)/f
    a = 1+dx*dx+dy*dy
    b = dx*center[0]+dy*center[1]+center[2]
    disc = b*b-a*(center@center-r*r)
    hit = disc >= 0
    index = y[hit], x[hit]
    if not hit.any() or obs['ink'][index].any():
        return None
    surface = (b[hit]-np.sqrt(disc[hit]))/a[hit]
    valid = (surface < z[index]) & (surface < obs['far']) & ~obs['old'][index]
    return dict(pixels=int(valid.sum()), fraction=float(valid.mean()), gap_px=gap)


def rank(p, observations):
    p = np.asarray(p)
    if area(p) < area(np.array(colors.MARKER_PROX_OFF))-1e-10:
        return None
    samples = [evaluate(p, obs) for obs in observations]
    if any(not s or s['pixels'] < colors.MIN_MARKER_PX or s['fraction'] < .5 for s in samples):
        return None
    return dict(center_m=p.tolist(), area_mm2=area(p), worst_fraction=min(s['fraction'] for s in samples),
                min_pixels=min(s['pixels'] for s in samples), gap_px=min(s['gap_px'] for s in samples),
                change_mm=float(np.linalg.norm(p-colors.MARKER_PROX_OFF)*1000), samples=samples)


def select(rows):
    return min(rows, key=lambda r: (-r['worst_fraction'], -r['gap_px'], r['change_mm'], r['index']),
               default=None)


def verify(root, out):
    spec = base.load(SPEC)
    screen = base.load(optics.verify(SCREEN, spec['screen_sha256']))
    check(screen['selected'] is None and screen['registration_sha256'] == base.sha256(root/'registration.json'),
          'wrong screen')
    paths = (SPEC, Path(__file__), SCREEN, Path(colors.__file__), Path(live.reader.__file__))
    out.mkdir(parents=True, exist_ok=False)
    write = base.write
    points = candidates(spec)
    write(out/'registration.json', dict(plan=spec, candidates=points,
          sources={p.name: base.sha256(p) for p in paths}))
    observations = []
    fk = camera.model()
    for case in screen['cases']:
        folder = root/case['name']
        d = base.load(optics.verify(folder/'run.json', case['run_sha256']))
        for name in spec['work_frames']:
            with camera.file_for(folder, name, d['captures'][name]) as frame:
                observations.append(observation(frame, fk))
    rows = []
    for index, point in enumerate(points):
        item = rank(point, observations)
        if item is not None:
            rows.append(dict(item, index=index))
    result = dict(id=spec['id'], registration_sha256=base.sha256(out/'registration.json'),
                  tested=len(points), frames=len(observations), eligible=[r['index'] for r in rows],
                  selected=select(rows))
    write(out/'summary.json', result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    report = verify(args.root, args.out)
    best = report['selected']
    print(len(report['eligible']), '/', report['tested'], 'selected', best and best['center_m'])
