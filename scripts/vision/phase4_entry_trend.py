"""Short lead for a stationary WORK camera using only the observed sheet and cutter readings."""
import numpy as np


def check(ok):
    if not ok:
        raise ValueError('unusable drift observation')


def array(values,shape):
    data = np.asarray(values,dtype=float)
    check(data.shape == shape and np.isfinite(data).all())
    return data


def trend(stamps,points_m):
    """Least-squares velocity, anchored at the most recent measurement for the final request."""
    times = array(stamps,(3,))
    check(times[0] >= 0. and np.allclose(np.diff(times),[5.30,.80],rtol=0.,atol=1.e-8))
    points = 1000.*array(points_m,(3,3))
    times = times-times[0]
    t = times-times.mean()
    velocity = (t@(points-points[-1]))/(t@t)
    shift = .375*velocity
    check(np.linalg.norm(shift) < .05)
    return shift


def offset(frames,observed):
    """Input is a chronological sequence for one held view. No task or simulator object."""
    check(len(frames) == 3)
    stamps,points,pixels = [],[],set()
    joints = array(frames[0]['joints'],(6,))
    for record in frames:
        photo,estimate = record['photo'],record['estimate']
        baseline,stamp,timing = record['baseline'],record['stamp'],record['timing']
        digest = photo['digest']
        check(isinstance(digest,str) and len(digest) == 64 and digest not in pixels
              and digest == timing['pixels'] == timing['image'] == photo['sha256']
              == estimate['sha256'] == baseline['sha256']
              and stamp == record['finished_stamp'] == timing['stamp']
              and np.allclose(array(record['jaws'],(2,)),0.,atol=1.e-6,rtol=0.)
              and np.allclose(array(record['joints'],(6,)),joints,atol=1.e-6,rtol=0.)
              and np.array_equal(record['joints'],estimate['joints'])
              and np.array_equal(record['joints'],baseline['joints'])
              and timing['compatible'] and not timing['issue'] and baseline['compatible']
              and not baseline['issue'] and not baseline['edge_issue'] and baseline['optical']['ok']
              and baseline['estimate']['state'] == 'compatible' and baseline['estimate']['ok']
              and 0. <= baseline['estimate']['angle_deg'] <= .10
              and estimate['compatible'] and estimate['optical']['ok'] and not estimate['issue'])
        points.append(observed(photo,estimate))
        stamps.append(stamp)
        pixels.add(digest)
    return trend(stamps,points)
