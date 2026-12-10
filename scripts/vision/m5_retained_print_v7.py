"""Read the whole-face retained print at one measured exposure, without actuation."""
import numpy as np
from scipy import ndimage

from cut_perception import _sheet_mask
from indexed_reference import _aperture, _contacts, _patch, _station


REDS = np.array((192, 205, 218, 239, 252), dtype=np.int16)
TOL = 3
OPAQUE = 104


def decode(rgb):
    """Invert the staged Lua ink exactly within the registered integer tolerance."""
    r, g, b = np.moveaxis(rgb.astype(np.int16), -1, 0)
    ri = np.searchsorted(REDS + TOL, r).clip(0, len(REDS)-1)
    gi, bi = np.rint((g-18)/14).astype(np.int16), np.rint((b-94)/14).astype(np.int16)
    code = ri+5*gi+25*bi
    known = ((abs(r-REDS[ri]) <= TOL) & (0 <= gi) & (gi < 5) & (0 <= bi) & (bi < 5)
             & (abs(g-18-14*gi) <= TOL) & (abs(b-94-14*bi) <= TOL) & (code < OPAQUE))
    return np.where(known, code, -1)


def measure(rgb, depth, focal, far):
    im, z = np.asarray(rgb), np.asarray(depth)
    result = dict(status='UNKNOWN', reason='invalid medium RGB-D', stations=[], central_faces=[],
                  local_mm=None, prefix_mm=None, motion_authorized=False)
    if (im.shape != (1920, 2560, 3) or im.dtype != np.uint8 or z.shape != im.shape[:2]
            or z.dtype.kind != 'f' or not (np.isfinite(far) and far > 0 and np.isfinite(focal)
                                           and abs(2*np.arctan(1280/focal)-np.pi/4) <= 1e-6)):
        return result
    ink = decode(im)
    yy, xx = np.nonzero(ink >= 0)
    if not len(xx):
        return dict(result, reason='no retained ink visible')
    y0, x0 = yy.min(), xx.min()
    roi = np.s_[y0:yy.max()+1, x0:xx.max()+1]
    lab, z = ink[roi], z[roi]
    pink = _sheet_mask(im[roi].astype(np.float32)) | (lab >= 0)
    # Undecoded sheet is opaque, never evidence of a through ray.
    lab = np.where(pink & (lab < 0), OPAQUE, lab)
    pp = np.array([1280-x0, 960-y0])
    contacts = _contacts(lab, z, far)
    stations = {}
    for j in range(1, 13):
        for lane, col in ((0, 9), (6, 14)):
            station = _station(lab, z, contacts, j, lane, pp, focal, far)
            if station is None:
                continue
            stations[j, col] = station
            result['stations'].append(dict(row=j, column=col, uv=(station[0]+[x0, y0]).tolist(),
                                           camera_m=station[1].tolist()))
    valid = np.isfinite(z) & (z > 0) & (z < far*.999)
    visible, suspect = set(), set()
    for j in range(13):
        for half, lane in ((0, 4), (1, 3)):
            face = lab == 8*j+lane
            if not face.any():
                continue
            suspect.add(j)
            patch = _patch(face & valid, 2)
            near_depth = ndimage.maximum_filter(np.where(patch, z, 0), size=3)
            same_surface = (ndimage.binary_dilation(patch) & valid & (abs(z-near_depth) < .002)
                            & np.isin(lab, [8*j+k for k in (1, 2, 5, 6, 7-lane)]))
            if patch.any() and same_surface.any():
                visible.add((j, half))
                result['central_faces'].append(dict(row=j, half=half, pixels=int(patch.sum())))
    openings = {j: ('visible central ink' if j in suspect else _aperture(lab, z, j, stations, far))
                for j in range(1, 12)}
    positive_rows = sorted(j for j, status in openings.items() if status == 'through')
    complete_faces = {j for j in range(13) if (j, 0) in visible and (j, 1) in visible}
    result.update(openings=openings, positive_open_rows=positive_rows, intact_face_pairs=sorted(complete_faces),
                  station_counts={str(col): sum(k == col for _, k in stations) for col in (9, 14)})
    candidates = [n for n in (8, 9, 10) if (n-1 in positive_rows
                  and n in complete_faces and n+1 in complete_faces
                  and any(t == n for t, _ in visible) and not any(j < n for j, _ in visible)
                  and not any(j >= n for j in positive_rows))]
    if len(candidates) == 1:
        n, = candidates
        return dict(result, status='LOCAL_BELOW' if n == 8 else 'LOCAL_TARGET', local_mm=n,
                    reason='local transition only; no proven continuous prefix from entry')
    return dict(result, reason='no uniquely bracketed bilateral through-opening followed by intact material')
