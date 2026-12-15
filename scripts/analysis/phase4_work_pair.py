"""Measure two independent WORK readers and the original pose checks, without control output."""
from concurrent.futures import wait
from hashlib import sha256
import json
from time import perf_counter_ns

import numpy as np

import phase4_entry_challenge_replay as readers
import phase4_entry_range as depth
from phase4_entry_challenge_replay import entry, projection, require


def digest(value):
    raw = json.dumps(value, allow_nan=False, sort_keys=True, separators=(',', ':')).encode()
    return sha256(raw).hexdigest()


def signature(photo, estimate):
    """Both full optical observations and the assisted solution. Exclude only call clocks."""
    return dict(edge=digest(photo['edge']['call']['observation']),
                blade=digest(photo['blade']['call']['observation']), pose=digest(estimate))


def observe(inputs, edge, blade, pool):
    if pool is None:
        bound = entry.pixel_digest(inputs)
        a = entry.expose(edge, inputs)
        b = entry.expose(blade, inputs)
    else:
        require(edge is not blade, 'readers must be independent')
        jobs = [pool.submit(entry.expose, reader, inputs) for reader in (edge, blade)]
        try:
            bound = entry.pixel_digest(inputs)
        finally:
            # Drain both readers even if fingerprinting or one of the two calls fails.
            wait(jobs)
        a,b = (job.result() for job in jobs)
    return bound, a, b


class Stream:
    """One ordered preparation per stream. Reject crossed exposures even if geometry matches."""
    def __init__(self, config, station, edge, blade, pool=None):
        self.config, self.station = config, station
        self.edge, self.blade, self.pool = edge, blade, pool
        self.stamp = -np.inf
        self.seen = set()

    def measure(self, inputs, image, stamp, joints, joint_image, joint_stamp):
        start = perf_counter_ns()
        require(image == joint_image and stamp == joint_stamp and np.isfinite(stamp)
                and stamp > self.stamp and image and all(not v.flags.writeable for v in inputs),
                'stale or unbound input')
        self.stamp = stamp
        q = projection.array(joints, (6,)).copy()
        pixels, edge, blade = observe(inputs, self.edge, self.blade, self.pool)
        require(pixels not in self.seen, 'reused pixels')
        self.seen.add(pixels)
        after_read = perf_counter_ns()
        photo = dict(sha256=image, digest=pixels, edge=edge, blade=blade)
        for part in (edge, blade):
            if not part['issue']:
                require(part['call']['observation']['digest'] == pixels, 'mixed reader response')
        baseline = readers.estimate(self.config, photo, q, self.station['rotation'])
        after_base = perf_counter_ns()
        result = depth.estimate(self.config, photo, q, self.station, baseline)
        good = bool(result['compatible'] and baseline['compatible'] and not result['issue'])
        end = perf_counter_ns()
        durations = dict(wall=end-start, sensors=after_read-start, original=after_base-after_read,
                         assisted=end-after_base)
        return dict(image=image, pixels=pixels, stamp=stamp, ns=durations,
                    edge_ms=edge['ms'], blade_ms=blade['ms'], compatible=good,
                    issue=edge['issue'] or blade['issue'] or result['issue'],
                    signature=signature(photo,result) if good else None)
