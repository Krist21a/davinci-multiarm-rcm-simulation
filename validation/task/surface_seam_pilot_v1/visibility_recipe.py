"""Post-hoc diagnostic on existing development data; not a camera or a control input."""
import json
from pathlib import Path
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT/'scripts/analysis'))
from ruler_optical_ceiling import inspect, surface
from capture_surface_seam import sha256, write_new


def inspect_work(run, phase, mm, ref, pred):
    row = next(f for f in run['rows'] if f['phase'] == phase and f['actual_mm'] == mm)
    folder = OUT/run['case']
    oracle = json.loads((folder/'oracle.json').read_bytes())
    if (not run['mechanics_ok'] or sha256(folder/'oracle.json') != run['oracle_sha256'] or
            'CAMERA_ADJUST' in oracle['visited'] or not np.allclose(oracle['view']['target'], [4.5, 0., .08])):
        raise ValueError('unmatched fixed-camera working case')
    frame = next(f for f in oracle['frames'] if f['key'] == row['key'])
    structure = folder/'structure'/(row['key']+'.npz')
    if sha256(structure) != frame['structure_sha256']:
        raise ValueError('unmatched structure')
    R, t = np.array(oracle['view']['applied_R']), np.array(oracle['view']['applied_t'])
    with np.load(structure, allow_pickle=False) as f:
        xyz, edges = f['nodes'], f['edges']
    mesh = {'nodes': xyz, 'tissue_alive': edges}
    # Scale 1 matches the sampled camera. Scale 4 is a sheet-only raster at the
    # same pose, not a second acquisition. The actual frame has all instruments.
    real = pred[row['key']]['ink']
    raster = inspect(mesh, R, t)
    mesh_faces = surface(edges)
    ids = mesh_faces[:, 1:]
    centres = xyz.reshape(-1, 3)[ids].mean(axis=1)
    verts = xyz.reshape(-1, 3)[ids]
    normals = np.cross(verts[:, 1]-verts[:, 0], verts[:, 2]-verts[:, 0])
    mag = np.linalg.norm(normals, axis=1)
    sight = t-centres
    incidence = np.abs(np.sum(sight*normals, axis=1))/(np.linalg.norm(sight, axis=1)*np.maximum(mag, 1e-20))
    cam = (verts-t)@R
    if (cam[:, :, 2] <= 0).any():
        raise ValueError('face behind camera')
    uv = cam[:, :, :2]/cam[:, :, 2:]*ref
    a, b = uv[:, 1]-uv[:, 0], uv[:, 2]-uv[:, 0]
    pixels = .5*np.abs(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0])
    i = ids[:, 0] % 24
    right = (i > 11) | ((i == 11) & (ids[:, 1] == ids[:, 0]+1))
    bands = []
    for j in (7, 8, 9, 10, 11):
        for s, side in enumerate(('left', 'right')):
            mask = (mesh_faces[:, 0] == j) & (i >= 7) & (i <= 15) & (right == s)
            if not mask.any():
                raise ValueError('no printed face in bank')
            bands.append(dict(row=j, side=side, actual_pixels=real[s][j],
                              material_area_mm2=float(mag[mask].sum()*5e5),
                              summed_projected_area_px2=float(pixels[mask].sum()),
                              median_ray_to_surface_deg=float(np.median(np.degrees(np.arcsin(np.clip(incidence[mask], 0, 1))))),
                              sheet_only_native_pixels=raster[0][side][j], sheet_only_4x_pixels=raster[-1][side][j]))
    return dict(case=run['case'], phase=phase, actual_mm=mm, key=row['key'], structure_sha256=sha256(structure), bands=bands)


if __name__ == '__main__':
    checked = OUT/'decision.json'
    predictions = OUT/'blind_predictions.json'
    score = json.loads(checked.read_bytes())
    if sha256(predictions) != score['prediction_sha256']:
        raise ValueError('blind result changed')
    pred = json.loads(predictions.read_bytes())['predictions']
    optics = json.loads((ROOT/'config/endoscope/endoscope.json').read_bytes())['camera']
    if optics['resolution'] != [640, 480] or optics['view_angle_deg'] != 70:
        raise ValueError('unsupported camera projection')
    focal = 320/np.tan(np.deg2rad(35))
    samples = [inspect_work(next(r for r in score['runs'] if r['case'] == name), phase, mm, focal, pred)
               for name, phase, mm in [('pull', 'pulled', 0), ('a', 'work', 8), ('b', 'work', 9)]]
    write_new(OUT/'visibility.json', dict(scope='Post-hoc sheet-only geometry; native RGB vs model raster, not a live tool-removal intervention. No change to the optical gate.',
              decision_sha256=sha256(checked), recipe_sha256=sha256(Path(__file__)),
              raster_sha256=sha256(ROOT/'scripts/analysis/ruler_optical_ceiling.py'), samples=samples))
    for item in samples:
        print(item['case'], [b for b in item['bands'] if b['row'] == 9])
