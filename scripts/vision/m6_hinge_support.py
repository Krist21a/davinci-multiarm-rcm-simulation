"""Same-exposure material distances from the visible outboard grasp to the opposite bank."""
import numpy as np
from scipy import ndimage

from m5_v3_perception_v11 import _observe


def contact_chords(f, rows):
    observed = _observe(f.rgb, f.depth, focal=f.focal, far=f.far, sigma=0., prefix_mm=0, goal_mm=9)
    if observed is None:
        return {}
    (left, right), ctx = observed
    _, z, valid, pink = ctx[:4]
    r, g, b = np.moveaxis(f.rgb, 2, 0)
    green = (r == 0) & (b == 0) & (g >= 40) & valid
    labels, _ = ndimage.label(green)
    pairs = [j for j in rows if j in left and j in right]
    if len(pairs) < 3:
        return {}
    a, c = (np.median([s[j] for j in pairs], axis=0) for s in (left, right))
    across = c-a
    if np.linalg.norm(across) < .0065:
        return {}
    across /= np.linalg.norm(across)
    candidates = []
    for index, obj in enumerate(ndimage.find_objects(labels), 1):
        yy, xx = obj
        roi = np.s_[max(yy.start-1,0):yy.stop+1, max(xx.start-1,0):xx.stop+1]
        mask = labels[roi] == index
        if mask.sum() < 8:
            continue
        contact = np.zeros(mask.shape, bool)
        for dy, dx in ((0,1),(0,-1),(1,0),(-1,0),(1,1),(-1,-1),(1,-1),(-1,1)):
            gy, gx = np.nonzero(mask)
            y, x = gy+dy, gx+dx
            good = (y>=0)&(x>=0)&(y<mask.shape[0])&(x<mask.shape[1])
            y, x, gy, gx = (v[good] for v in (y,x,gy,gx))
            hit = pink[roi][y,x] & (abs(z[roi][y,x]-z[roi][gy,gx]) <= .003)
            contact[y[hit],x[hit]] = True
        y, x = np.nonzero(contact)
        if len(y) < 3:
            continue
        y, x = y+roi[0].start, x+roi[1].start
        depth = z[y,x]
        xy = (np.array(z.shape[::-1])/2-np.column_stack((x,y))-.5)*depth[:,None]/f.focal
        point = np.median(np.column_stack((xy,depth)), axis=0)
        if .001 <= (a-point)@across <= .012:
            candidates.append(point)
    if len(candidates) != 1:
        return {}
    return {j:float(np.linalg.norm(right[j]-candidates[0])) for j in pairs}
